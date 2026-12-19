"""Image-to-answer CLI. Run from the project root with python -m cv.qa."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

from cv.contracts.nlp_bundle import build_bundle
from .engine import answer
from .questions import parse
from .visual_evidence import enforce_visual_evidence


PROFILES = ("D4","I4+C4")


def run_export(export, question, review=None, *, source, export_sha256=None):
    bundle = build_bundle(export,source=source,export_sha256=export_sha256)
    bundle["cv_evidence"]["unit_transport"] = export.get("unit_transport")
    return {"answer":answer(question,bundle,review),"bundle":bundle}


def image_engine(profile="D4"):
    if profile not in PROFILES:
        raise ValueError("Unknown CV profile")
    cv = str(Path(__file__).resolve().parents[1])
    if cv not in sys.path:
        sys.path.insert(0,cv)
    from chart_data_extractor import ChartDataExtractor, Options
    return ChartDataExtractor(horizontal=True,options=Options(units=True,geometry=True,trace=True),
                              day5_variant="C4" if profile=="I4+C4" else None)


def extract_image(path, profile="D4", engine=None):
    engine = engine if engine is not None else image_engine(profile)
    export, rgb = engine.extract(path)
    if profile=="I4+C4":
        from cv.cv4_identity import refine
        export,trace=refine(export,rgb,export.get("ocr_texts",[]),engine.reader,variant="I4")
        return export,trace
    return export,None


def run_image(path,question,review=None,*,profile="D4",engine=None):
    from PIL import Image
    start=perf_counter()
    try:
        with Image.open(path) as source:
            source.verify()
    except (SyntaxError,OSError,Image.DecompressionBombError) as exc:
        return {"profile":profile,"answer":{"question":question,"plan":parse(question),"status":"invalid_image",
                "text":"Abstention — image illisible","reason":type(exc).__name__,"result":None,"unit":None,
                "sources":[],"limits":[]},"cv_export":None,"bundle":None,"seconds":perf_counter()-start}
    export,experimental=extract_image(path,profile,engine)
    extracted=perf_counter()
    payload=run_export(export,question,review,source="cv_export")
    enforce_visual_evidence(payload,export,review,path)
    return {"profile":profile,"cv_export":export,"experimental_trace":experimental,**payload,
            "seconds":perf_counter()-start,"cv_seconds":extracted-start,"qa_seconds":perf_counter()-extracted}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image",type=Path)
    inputs.add_argument("--export",type=Path,help="Replay a saved CV export")
    parser.add_argument("--question",required=True)
    parser.add_argument("--profile",choices=PROFILES,default="D4")
    parser.add_argument("--nlp",choices=("rules_v1",),default="rules_v1")
    parser.add_argument("--review",type=Path,help="Trusted image-bound structure assessment")
    parser.add_argument("--source-image",type=Path,help="Original image for numeric verification in export mode")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    review=json.loads(args.review.read_bytes()) if args.review else None
    if args.image:
        payload=run_image(args.image,args.question,review,profile=args.profile)
    else:
        raw=args.export.read_bytes()
        export=json.loads(raw)
        payload=run_export(export,args.question,review,source=args.export.as_posix(),
                           export_sha256=hashlib.sha256(raw).hexdigest())
        enforce_visual_evidence(payload,export,review,args.source_image or export.get("source"))
    if args.output:
        with args.output.open("x",encoding="utf-8") as handle:
            json.dump(payload,handle,ensure_ascii=False,allow_nan=False,indent=2)
            handle.write("\n")
    else:
        print(json.dumps(payload,ensure_ascii=True,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
