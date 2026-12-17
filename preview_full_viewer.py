"""Offline preview of the integrated PACS user interface.

Run as its own Streamlit app on localhost. It uses exclusively synthetic
patients and images, in-memory notes/reports, and a visibly labeled mock AI
overlay. It does not import the real session, reading, DICOM storage or AI
services, access Firebase, or alter any project source file.
"""
from pathlib import Path
import ast
import datetime as dt
import types
import runpy
import copy

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import streamlit as st

ROOT = Path(__file__).resolve().parent
VIEWER = ROOT / "views" / "viewer.py"
PROCESSING = ROOT / "service_modules" / "image_processing.py"
st.set_page_config(page_title="PACS 전체 UI 미리보기", layout="wide")
st.warning("오프라인 미리보기 · 모든 환자/영상은 합성 예제입니다. AI 버튼은 모의 결과만 표시하며 실제 모델이나 Firebase에는 연결하지 않습니다. 입력한 메모는 현재 세션에만 남습니다.")

WAITING, READING, COMPLETED = "waiting", "reading", "completed"
STATUS_NAMES = {WAITING: "판독 대기", READING: "판독 중", COMPLETED: "판독 완료"}
ACTOR = types.SimpleNamespace(uid="preview-doctor", email="preview@example.invalid")
STATE_KEY = "_synthetic_pacs_preview"


class PreviewError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message


def now():
    return dt.datetime.now(dt.timezone.utc)


def phantom(seed):
    """Schematic grayscale image only, not a real patient image."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:512, :512]
    body = ((x-256)/205)**2 + ((y-264)/240)**2 <= 1
    left = ((x-174)/80)**2 + ((y-245)/167)**2 <= 1
    right = ((x-338)/80)**2 + ((y-245)/167)**2 <= 1
    a = np.full((512, 512), 12., dtype=np.float32)
    a[body] = 108.
    a[(left | right) & body] = 48.
    a[((x-266)/75)**2+((y-315)/97)**2<=1] = 140.
    a[(abs(x-256)<12)&body] = 160.
    for i in range(7):
        rib = abs(y-(100 + i*36 + 0.0016*(x-256)**2)) < 3
        a[rib & body] += 33.
    a += rng.normal(0, 3, a.shape)
    im = Image.fromarray(np.clip(a, 0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1))
    ImageDraw.Draw(im).text((12, 12), "SYNTHETIC DEMO - NOT A REAL XRAY", fill=235)
    return im


def setup():
    if STATE_KEY in st.session_state:
        return
    studies, series, instances, images = {}, {}, {}, {}
    for i, date in enumerate(("20261217", "20261216", "20261215"), 1):
        study, se = f"demo-study-{i}", f"demo-series-{i}"
        status = READING if i == 1 else WAITING
        studies[study] = dict(study_uid=study, patient_key=f"demo-patient-{i}", patient_id=f"P{i:03}",
                              patient_name=f"가상 환자 {chr(64+i)}", study_date=date,
                              modalities=["DX"], description="합성 흉부 예제", accession_number=f"DEMO-{i:03}",
                              status=status, reader_uid=ACTOR.uid if i==1 else None,
                              reader_email=ACTOR.email if i==1 else None,
                              read_started_at=now() if i==1 else None)
        series[study] = [dict(series_uid=se, series_number=1, modality="DX", description="합성 예제", num_instances=3)]
        instances[se] = []
        for j in range(1, 4):
            uid = f"demo-image-{i}-{j}"
            instances[se].append(dict(sop_uid=uid, instance_number=j))
            images[uid] = phantom(i*10+j)
    st.session_state[STATE_KEY] = dict(studies=studies, series=series, instances=instances, images=images,
                                     notes={}, reports={}, history={}, revisions={}, processing={}, annotations={})


setup()


def data():
    return st.session_state[STATE_KEY]


def items(key, uid):
    return data()[key].setdefault(uid, [])


def clone(value):
    return copy.deepcopy(value)


def study(uid):
    if uid not in data()["studies"]:
        raise PreviewError("가상 검사만 사용할 수 있습니다.")
    return data()["studies"][uid]


def status_of(s):
    return (s or {}).get("status", WAITING)


def allowed_actions(s, actor):
    if s is None:
        return set()
    if status_of(s) == WAITING:
        return {"claim"}
    if status_of(s) == READING and s.get("reader_uid") == actor.uid:
        return {"release", "save", "complete", "process", "note", "annotate"}
    return {"addendum"} if status_of(s) == COMPLETED else set()


def ensure(uid, actor, action):
    if action not in allowed_actions(study(uid), actor):
        raise PreviewError("현재 가상 판독 상태에서는 사용할 수 없는 기능입니다.")


def change(uid, actor, action, status):
    s = study(uid)
    ensure(uid, actor, action)
    s.update(status=status, reader_uid=actor.uid if status==READING else None,
             reader_email=actor.email if status==READING else None)
    if status == READING:
        s["read_started_at"] = now()
    if status == COMPLETED:
        s["read_completed_at"] = now()
    items("history", uid).append(dict(at=now(), action=action, to_status=status, actor_email=actor.email))


def claim(uid, actor): change(uid, actor, "claim", READING)
def release(uid, actor): change(uid, actor, "release", WAITING)


def save_report(uid, actor, findings, impression):
    ensure(uid, actor, "save")
    report = dict(findings=findings, impression=impression, status="draft", author_email=actor.email)
    data()["reports"][uid] = report
    items("revisions", uid).append(dict(kind="draft", at=now(), actor_email=actor.email, **report))


def complete(uid, actor, findings, impression):
    ensure(uid, actor, "complete")
    if not impression.strip():
        raise PreviewError("결론을 입력하세요.")
    save_report(uid, actor, findings, impression)
    report = data()["reports"][uid]
    report.update(status="final", finalized_by=actor.email)
    items("revisions", uid).append(dict(kind="final", at=now(), actor_email=actor.email, **report))
    change(uid, actor, "complete", COMPLETED)


def add_addendum(uid, actor, text):
    ensure(uid, actor, "addendum")
    items("revisions", uid).append(dict(kind="addendum", at=now(), actor_email=actor.email, text=text))


def add_note(uid, actor, text, sop_uid=None):
    ensure(uid, actor, "note")
    if not text.strip():
        raise PreviewError("메모를 입력하세요.")
    items("notes", uid).append(dict(text=text, sop_uid=sop_uid, actor_email=actor.email, at=now()))


def add_annotation(uid, actor, **kwargs):
    ensure(uid, actor, "annotate")
    ans = items("annotations", uid)
    ans.append(dict(id=f"annotation-{len(ans)+1}", actor_uid=actor.uid,
                    actor_email=actor.email, at=now(), **kwargs))


def delete_annotation(uid, actor, ann_id):
    ensure(uid, actor, "annotate")
    for a in items("annotations", uid):
        if a["id"] == ann_id and a["actor_uid"] == actor.uid:
            a["deleted"] = True
            return


def record_processing(uid, actor, **kwargs):
    ensure(uid, actor, "process")
    items("processing", uid).append(dict(study_uid=uid, at=now(), actor_email=actor.email, **kwargs))


def load_instance_image(uid):
    if uid not in data()["images"]:
        raise PreviewError("가상 영상만 표시할 수 있습니다.")
    return data()["images"][uid].copy()


def load_window_pixels(uid):
    im = load_instance_image(uid)
    return (np.array(im, dtype=float), False) if im.mode == "L" else (None, False)


def load_window_image(uid, width, level):
    values, _ = load_window_pixels(uid)
    if values is None:
        return load_instance_image(uid)
    if width < 1:
        raise ValueError("Window Width는 1 이상이어야 합니다.")
    if width == 1:
        v = np.where(values > level-.5, 255, 0)
    else:
        v = np.clip(((values-(level-.5))/(width-1)+.5)*255, 0, 255)
    return Image.fromarray(v.astype("uint8"))


def mock_ai(sop_uid, actor):
    """Illustrative colored rectangles, no ML, no diagnosis or clinical measurement."""
    for sid, se_list in data()["series"].items():
        for se in list(se_list):
            uid = se["series_uid"]
            if not any(z["sop_uid"] == sop_uid for z in data()["instances"][uid]):
                continue
            ensure(sid, actor, "process")
            if se.get("derived_from"):
                raise PreviewError("이미 모의 결과입니다.")
            result_se, result_sop = uid+"-mock-"+sop_uid, sop_uid+"-mock"
            status = "duplicate" if result_sop in data()["images"] else "success"
            if status == "success":
                im = load_instance_image(sop_uid).convert("RGB")
                draw = ImageDraw.Draw(im)
                draw.rectangle((95, 100, 225, 360), outline="#59c9f0", width=3)
                draw.rectangle((287, 100, 417, 360), outline="#59c9f0", width=3)
                draw.rectangle((198, 235, 316, 395), outline="#e48ee8", width=3)
                draw.rectangle((0, 462, 512, 512), fill=(20, 20, 20))
                draw.text((12, 475), "MOCK AI OVERLAY - NO MODEL OR DIAGNOSIS", fill="white")
                data()["images"][result_sop] = im
                se_list.append(dict(series_uid=result_se, series_number=len(se_list)+1, modality="DX",
                                    description="AI 모의 결과 (실제 모델 아님)", num_instances=1, derived_from=uid))
                data()["instances"][result_se] = [dict(sop_uid=result_sop, instance_number=1)]
            return dict(status=status, study_uid=sid, series_uid=result_se, sop_uid=result_sop, ctr=None)
    raise PreviewError("가상 원본 영상이 없습니다.")


class PreviewSession:
    """Synthetic identity restricted to this offline preview process."""
    @staticmethod
    def require_role(role):
        if role != "doctor":
            raise PreviewError("가상 판독의 미리보기 전용입니다.")
    @staticmethod
    def actor():
        return ACTOR
    @staticmethod
    def allowed(role, force=False):
        return role == "doctor"
    @staticmethod
    def sign_out():
        st.session_state.viewer_patient = None
        st.session_state.viewports = None
        st.session_state.ctl_bound = None
        st.session_state.worklist_nonce = st.session_state.get("worklist_nonce", 0)+1


reading = types.SimpleNamespace(
    COMPLETED=COMPLETED, READING=READING, WAITING=WAITING, STATUS_NAMES=STATUS_NAMES,
    LESION_LABELS=["교육용 예시 영역", "관심 영역", "기타"], ReadingError=PreviewError, status_of=status_of,
    get_study=lambda uid:clone(study(uid)), get_report=lambda uid:clone(data()["reports"].get(uid, {})),
    list_status_history=lambda uid:clone(items("history", uid)), list_revisions=lambda uid:clone(items("revisions", uid)),
    list_notes=lambda uid:clone(items("notes", uid)), list_processing=lambda uid:clone(items("processing", uid)),
    list_annotations=lambda uid, include_deleted=False:clone([a for a in items("annotations", uid) if include_deleted or not a.get("deleted")]),
    allowed_actions=allowed_actions, ensure_can_process=lambda uid, actor:ensure(uid, actor, "process"),
    claim=claim, release=release, save_report=save_report, complete=complete, add_addendum=add_addendum,
    add_note=add_note, add_annotation=add_annotation, delete_annotation=delete_annotation, record_processing=record_processing,
    ACTION_NAMES={"claim":"판독 시작","release":"판독 포기","complete":"판독 완료"},
    REVISION_NAMES={"draft":"임시 저장","final":"확정","addendum":"추가 판독"},
)

# Do not share cached synthetic drafts across different browser sessions.
def preview_cache(*a, **kw):
    def wrap(fn):
        fn.clear = lambda: None
        return fn
    return wrap


def run():
    if not VIEWER.is_file() or not PROCESSING.is_file():
        st.error("이 파일을 asdfasdf 프로젝트 루트에 넣으세요.")
        st.stop()
    # Only import the mathematical image-processing module, not real services.
    processing_tree = ast.parse(PROCESSING.read_text(encoding="utf-8"))
    for node in ast.walk(processing_tree):
        if isinstance(node, ast.Import):
            assert all(x.name.split(".")[0] in {"numpy", "PIL", "skimage", "math"} for x in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and (node.module or "").split(".")[0] in {"numpy","PIL","skimage","math"}
    algorithms = runpy.run_path(str(PROCESSING))
    bindings = dict(
        __file__=str(VIEWER), __name__="__pacs_offline_preview__",
        Session=PreviewSession, reading=reading, COMPLETED=COMPLETED, READING=READING, WAITING=WAITING,
        LESION_LABELS=reading.LESION_LABELS, STATUS_NAMES=STATUS_NAMES, ReadingError=PreviewError, status_of=status_of,
        AI_MODALITIES=("DX",), AIError=PreviewError, model_name=lambda:"MOCK-ONLY", run_on_instance=mock_ai,
        ai_supports=lambda modality:modality=="DX",
        STATUS_DUPLICATE="duplicate", STATUS_ERROR="error", DicomStoreError=PreviewError,
        list_recent_studies=lambda limit:clone(list(data()["studies"].values())[:limit]),
        list_series=lambda uid:clone(data()["series"].get(uid, [])),
        list_instances=lambda uid:clone(data()["instances"].get(uid, [])),
        load_instance_image=load_instance_image, load_window_pixels=load_window_pixels, load_window_image=load_window_image,
        preview_cache=preview_cache,
    )
    for name in ("EQUALIZE_METHODS","adjust_brightness_gamma","analyze_roi","draw_roi_box","equalize_histogram","apply_unsharp_mask"):
        bindings[name] = algorithms[name]

    s = VIEWER.read_text(encoding="utf-8")
    # Clear labeling, and restrict the preview to the synthetic worklist.
    s = s.replace('"AI 처리",', '"AI 처리 (모의)",')
    s = s.replace('AI 폐·심장 분할 + CTR', 'AI 모의 결과 (실제 모델/CTR 아님)')
    s = s.replace('PACS 저장소 (실제) · 워크리스트', '가상 워크리스트')
    s = s.replace('["가상 워크리스트", "로컬 파일", "PACS 저장소 (테스트)"]', '["가상 워크리스트"]')
    s = s.replace("CTR을 잴 수 없습니다 (폐 양쪽 또는 심장 영역이 충분히 잡히지 않음).", "모의 예제이며 측정값은 제공하지 않습니다.")
    s = s.replace('"로그아웃", on_click=Session.sign_out', '"워크리스트로 돌아가기 (미리보기)", on_click=Session.sign_out')
    s = s.replace('활성 화면 영상의 폐·심장을 AI로 분할해 같은 검사의 새 시리즈로 저장합니다.', '가상 화면에 예시 색상 상자를 표시합니다. 실제 모델은 실행하지 않습니다.')
    s = s.replace("@st.cache_data(", "@preview_cache(")
    tree = ast.parse(s, filename=str(VIEWER))
    # Remove only the service imports in the in-memory copy, and resolve all
    # those names against the isolated synthetic bindings above. Fail closed
    # if a future viewer uses a service/import not present in this demo.
    allowed_modules = {"service_modules", "service_modules.ai_processing", "service_modules.reading",
                       "service_modules.dicom_store", "service_modules.image_processing", "service_modules.session"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("service_modules"):
            assert node.module in allowed_modules and all((a.asname or a.name) in bindings for a in node.names)
            continue
        body.append(node)
    tree.body = body
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module in {"pydicom.pixels","pydicom.data","google.api_core.exceptions","PIL"}
        elif isinstance(node, ast.Import):
            assert all(a.name in {"pathlib","hashlib","io","numpy","pydicom","streamlit"} for a in node.names)
    exec(compile(tree, str(VIEWER), "exec"), bindings)


if __name__ == "__main__":
    run()
