"""Sealed development evaluation for the Day 9 chart QA pilot."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import shutil
from statistics import mean
from time import perf_counter

from cv.qa.__main__ import extract_image, image_engine, run_export
from cv.qa.engine import answer
from cv.qa.questions import identity
from cv.contracts.nlp_bundle import build_bundle
from .evaluator import sha256
from .run_day4_ablation import read, verify, write, write_csv
from .run_day5_ablation import DAY4
from .run_day7_ablation import DAY6
from .run_day8_ablation import DAY7, historical_check
from .run_p23_matcher_v2 import load_legacy

DAY8=Path("results/benchmark/day8_geometry_20261209_reviewed")
CODE=("cv/qa/__main__.py","cv/qa/engine.py","cv/qa/questions.py","cv/benchmark/run_day9.py",
      "cv/contracts/nlp_bundle.py","cv/chart_data_extractor.py")


def preflight():
    check=historical_check()
    artifacts=read(DAY8/"predictions_sha256.json")
    verify(artifacts)
    verify(read(DAY8/"variant_manifest.json")["code_sha256"])
    examples={}
    for path in sorted((DAY8/"nlp_examples").glob("*.json")):
        from cv.contracts.validation import validate_chart
        sample=read(path)
        validate_chart(sample["chart_data"])
        assert len(sample["chart_data"]["cells"])==len(sample["cv_evidence"]["cells"])
        examples[path.stem]=sha256(path)
    assert len(examples)==5
    return {**check,"day8_paths_verified":len(artifacts),"day8_examples":examples}


def prepare(out):
    historical=preflight()
    out.mkdir(parents=True,exist_ok=False)
    day7=read(DAY7/"variant_manifest.json")
    catalog={c["chart_id"]:c for c in day7["cases"]}
    s="synthetic_simple_horizontal_1"
    h="synthetic_simple_horizontal_2"
    g="synthetic_grouped_1"
    v="synthetic_simple_vertical_1"
    f="day7_horizontal_key"
    p="two_col_41417"
    stack="multi_col_60860"
    cases={
        s:("simple","Generated horizontal chart. Four visible category labels.",True,True),
        h:("simple","Generated horizontal chart. Four visible category labels.",True,False),
        g:("grouped","Visible paired bars and North/South legend.",True,False),
        v:("simple","Generated vertical chart. Four visible category labels.",True,False),
        f:("grouped","Generated horizontal chart with paired bars and two legend entries.",False,False),
        p:("simple","Day 8 image inspection. Single bar per labelled category.",False,True),
        stack:("stacked","Day 8 visual audit. Three contiguous color bands repeated by year.",False,True),
        "synthetic_stacked_1":("stacked","Visible stacked sections per category.",False,True),
        "5249":("diverging","Opposed bar segments around a shared origin in the Day 3 audit.",False,False),
    }
    verify(read(DAY7/"reference_seal.json"))
    refs=read(DAY6/"sealed/reference.json")+read(DAY7/"sealed/fixtures.json")
    legacy,parse_number=load_legacy()
    p23={r["image_id"]:r for r in read(DAY4/"run_manifest.json")["records"]}
    oracle={}
    for chart,(structure,_,_,_) in cases.items():
        if chart in p23:
            rr,_=legacy.load_reference(Path(p23[chart]["reference_path"]),chart,parse_number)
            # The figure labels counts of hate-crime incidents. Other P2.3 tables
            # are used only to test chart-level rejection.
            oracle[chart]=[{"category":r["category"],"series":None,"value":r["value"],"unit":"count"}
                           for r in rr] if chart==p else []
        else:
            oracle[chart]=[{"category":r["category"],"series":None if structure=="simple" else r["series"],
                            "value":r["normalized_value"],"unit":r["canonical_unit"]}
                           for r in refs if r["chart_id"]==chart]
    jobs=[]
    expectations={}
    def job(chart,question,intent,*,number=None,comparison=None,entities=(),text=None,refusal=None,demo=None):
        key=f"q{len(jobs)+1:02}"
        jobs.append({"id":key,"chart":chart,"question":question,"demo":demo})
        expectations[key]={"intent":intent,"number":number,"comparison":comparison,"text":text,
                           "unit":"count" if number is not None else None,
                           "entities":list(entities),"refusal":refusal}
    job(s,'Valeur "Atlas"',"lookup",number=54,entities=[["Atlas",None]],demo="01_lookup")
    job(s,'Compare "Atlas" and "Birch"',"compare",comparison="second_greater",text="Atlas < Birch",
        entities=[["Atlas",None],["Birch",None]],demo="02_comparison")
    job(s,"Somme","sum",number=157,entities=[["Atlas",None],["Birch",None],["Cedar",None],["Delta",None]],
        demo="03_complete_sum")
    job(s,"Moyenne","mean",number=39.25,entities=[["Atlas",None],["Birch",None],["Cedar",None],["Delta",None]])
    job(s,"Maximum","maximum",number=56,entities=[["Atlas",None],["Birch",None],["Cedar",None],["Delta",None]])
    job(s,"Minimum","minimum",number=12,entities=[["Atlas",None],["Birch",None],["Cedar",None],["Delta",None]])
    job(h,'Difference "Birch" minus "Cedar"',"difference",number=20,entities=[["Birch",None],["Cedar",None]])
    job(h,'Mean: "Atlas"; "Cedar"',"mean",number=54.5,entities=[["Atlas",None],["Cedar",None]])
    job(s,"Résumé","summary",text="Catégories observées — Atlas, Birch, Cedar, Delta")
    job(s,'Valeur "Omega"',"lookup",refusal="unknown_category")
    job(s,"Valeur Atlas",None,refusal="ambiguous_question")
    job(s,"Médiane",None,refusal="unsupported_operation")
    job(s,'Value "Atlas" [unit=percent]',"lookup",refusal="incompatible_units")
    job(g,'Value "Atlas" series "North"',"lookup",number=56,entities=[["Atlas","North"]])
    job(g,'Valeur "Atlas"',"lookup",refusal="ambiguous_series")
    vertical_value=next(r["value"] for r in oracle[v] if r["category"]=="Atlas")
    job(v,'Value "Atlas"',"lookup",number=vertical_value,entities=[["Atlas",None]])
    job(f,'Value "North region" series "Retail"',"lookup",number=23,entities=[["North region","Retail"]])
    job(p,'Valeur "Homicide"',"lookup",number=1,entities=[["Homicide",None]],demo="04_missing_value")
    job(p,'Valeur "Physical assault"',"lookup",number=241,entities=[["Physical assault",None]])
    job(p,"Maximum","maximum",number=max(r["value"] for r in oracle[p] if r["value"] is not None))
    job(stack,'Valeur "2012" série "Agriculture"',"lookup",refusal="unsupported_structure",demo="05_missed_stack")
    job("synthetic_stacked_1","Maximum","maximum",refusal="unsupported_structure")
    job("5249","Maximum","maximum",refusal="unsupported_structure")
    sources={}
    for chart,(structure,evidence,complete,live) in cases.items():
        case=catalog[chart]
        visible=None
        if complete and structure=="simple":
            # Category inventory read from the controlled rendering, not from the oracle table.
            visible=[{"category":name} for name in ("Atlas","Birch","Cedar","Delta")]
        review={"image_sha256":case["image_sha256"],"structure":structure,"evidence":evidence,
                "visible_identities":visible}
        sources[chart]={k:case[k] for k in ("image","image_sha256","corpus","orientation")}
        sources[chart].update(review=review,live=live)
        write(out/"reviews"/(chart+".json"),review)
    write(out/"sealed"/"truth.json",{"expectations":expectations,"tables":oracle,
          "tolerance":{"count":0.5,"percent":0.5},"scope":"development_only"})
    write(out/"manifest.json",{"inputs":sources,"questions":jobs,"profile":"D4",
          "historical":historical,"truth_sha256":sha256(out/"sealed"/"truth.json"),
          "code":{f:sha256(Path(f)) for f in CODE}})


def predict(out):
    manifest=read(out/"manifest.json")
    verify(manifest["code"])
    paths=[out/"manifest.json"]
    engine=None
    for chart,case in manifest["inputs"].items():
        path=Path(case["image"])
        verify({case["image"]:case["image_sha256"]})
        started=perf_counter()
        if case["live"]:
            if engine is None:
                engine=image_engine()
                started=perf_counter()
            base,_=extract_image(path,engine=engine)
            modes={"D4_live":base}
        else:
            modes={}
        modes.update({mode:read(DAY7/"predictions"/arm/chart/"extraction.json")
                      for mode,arm in (("D4_replay","I0"),("I4+C4_replay","I4+C4"))
                      if (DAY7/"predictions"/arm/chart/"extraction.json").exists()})
        cv_seconds=perf_counter()-started if case["live"] else None
        for mode,export in modes.items():
            if export["source_sha256"]!=case["image_sha256"]:
                raise ValueError("Prediction is bound to another image")
            target=out/"exports"/mode/(chart+".json")
            write(target,export)
            paths.append(target)
            for job in (j for j in manifest["questions"] if j["chart"]==chart):
                start=perf_counter()
                payload=run_export(export,job["question"],case["review"],source=target.as_posix(),
                                   export_sha256=sha256(target))
                qa_seconds=perf_counter()-start
                dst=out/"predictions"/mode/(job["id"]+".json")
                write(dst,{"id":job["id"],"profile":mode,"qa_seconds":qa_seconds,
                           "image_to_answer_seconds":cv_seconds+qa_seconds if mode=="D4_live" else None,
                           **payload})
                paths.append(dst)
        for job in (j for j in manifest["questions"] if j["chart"]==chart and j["demo"]):
            folder=out/"demo"/job["demo"]
            write(folder/"question.json",{"id":job["id"],"question":job["question"],"review":case["review"]})
            shutil.copyfile(path,folder/"image.png")
            shutil.copyfile(out/"exports/D4_live"/(chart+".json"),folder/"extraction.json")
            shutil.copyfile(out/"predictions/D4_live"/(job["id"]+".json"),folder/"answer.json")
            paths.extend(folder.iterdir())
        print(chart,*modes,flush=True)
    write(out/"predictions_sha256.json",{path.as_posix():sha256(path) for path in paths})


def oracle_answer(case, table, question):
    raw={"chart_id":"oracle","image":"oracle.png","source_sha256":case["image_sha256"],
         "chart_type":"h_bar" if case["orientation"]=="h_bar" else "v_bar","status":"success",
         "rows":[{**row,"series_id":row["series"] or "single"} for row in table]}
    review=dict(case["review"])
    if review["structure"] in ("simple","grouped") and table:
        review["visible_identities"]=[{"category":r["category"],"series":r["series"]} for r in table]
    return answer(question,build_bundle(raw,source="sealed_reference_table"),review,table=True)


def score(out):
    frozen=read(out/"predictions_sha256.json")
    verify(frozen)
    manifest=read(out/"manifest.json")
    verify(manifest["code"])
    sealed=out/"sealed"/"truth.json"
    verify({sealed.as_posix():manifest["truth_sha256"]})
    truth=read(sealed)
    rows=[]
    for job in manifest["questions"]:
        case=manifest["inputs"][job["chart"]]
        expected=truth["expectations"][job["id"]]
        predictions={m.name:read(m/(job["id"]+".json")) for m in (out/"predictions").iterdir()
                     if (m/(job["id"]+".json")).exists()}
        start=perf_counter()
        oracle=oracle_answer(case,truth["tables"][job["chart"]],job["question"])
        predictions["NLP_reference"]={"answer":oracle,"qa_seconds":perf_counter()-start,"image_to_answer_seconds":None}
        write(out/"reference_nlp"/(job["id"]+".json"),oracle)
        for mode,pred in predictions.items():
            a=pred["answer"]
            answered=a["status"] in ("answered","partial_answer")
            entities=[identity(s["category"]["raw"],s["series"]["raw"]) for s in a["sources"]
                      if isinstance(s.get("category"),dict)]
            expected_keys=[identity(*key) for key in expected["entities"]]
            entity_correct=(set(entities)==set(expected_keys) if expected_keys else None)
            numeric=expected["number"] is not None
            text=expected["text"] is not None
            admissible=expected["refusal"] is None
            numeric_correct=bool(numeric and answered and a["result"] is not None and a["unit"]==expected["unit"] and
                                 math.isclose(a["result"],expected["number"],abs_tol=truth["tolerance"][a["unit"]],rel_tol=0))
            text_correct=bool(text and answered and a["text"]==expected["text"])
            correct=admissible and answered and (numeric_correct if numeric else text_correct)
            grounded=not answered or bool(a["sources"])
            outcome=("correct_answer" if correct else "correct_abstention" if not answered and not admissible else
                     "incorrect_abstention" if not answered else "answer_despite_insufficient_evidence" if not admissible
                     else "incorrect_answer")
            attributable_value_error = (mode != "NLP_reference" and outcome == "incorrect_answer" and
                                        numeric and a["plan"]["intent"]=="lookup" and entity_correct and
                                        a["unit"]==expected["unit"] and len(a["sources"])==1 and
                                        a["result"]==a["sources"][0]["value"]["value"])
            rows.append({"id":job["id"],"chart":job["chart"],"mode":mode,"corpus":case["corpus"],
                         "question":job["question"],"expected_intent":expected["intent"],
                         "intent_correct":a["plan"]["intent"]==expected["intent"] and expected["intent"] is not None,
                         "entity_correct":entity_correct,"expected_answerable":admissible,"numeric_target":numeric,
                         "text_target":text,"numeric_correct":numeric_correct,"text_correct":text_correct,
                         "answered":answered,"outcome":outcome,"grounded":grounded,"reason":a["reason"],
                         "attribution":"none" if outcome in ("correct_answer","correct_abstention") else
                           "NLP_or_reference" if mode=="NLP_reference" else
                           "CV_evidence" if attributable_value_error or a["reason"] in ("entity_not_observed","unit_not_explicit",
                           "value_missing","identity_not_unique","series_not_resolved","calibration_domain_insufficient")
                           else "integration_policy",
                         "qa_seconds":pred["qa_seconds"],"image_to_answer_seconds":pred["image_to_answer_seconds"]})
    write_csv(out/"per_question.csv",rows)
    grouped=defaultdict(list)
    for row in rows:
        grouped[row["mode"],row["corpus"]].append(row)
        grouped[row["mode"],"all"].append(row)
    metrics=[]
    for (mode,corpus),batch in sorted(grouped.items()):
        result={k:sum(r[k] for r in batch) for k in ("intent_correct","expected_answerable","numeric_target",
                         "text_target","numeric_correct","text_correct","answered")}
        e2e=[r["image_to_answer_seconds"] for r in batch if r["image_to_answer_seconds"] is not None]
        metrics.append({"mode":mode,"corpus":corpus,"questions":len(batch),**result,
                        "intent_targets":sum(r["expected_intent"] is not None for r in batch),
                        "entity_correct":sum(r["entity_correct"] is True for r in batch),
                        "entity_targets":sum(r["entity_correct"] is not None for r in batch),
                        **{status:sum(r["outcome"]==status for r in batch) for status in ("correct_answer",
                           "correct_abstention","incorrect_abstention","incorrect_answer","answer_despite_insufficient_evidence")},
                        "ungrounded":sum(not r["grounded"] for r in batch),
                        "mean_qa_seconds":mean(r["qa_seconds"] for r in batch),
                        "mean_image_to_answer_seconds":mean(e2e) if e2e else None})
    write(out/"metrics.json",metrics)
    write_csv(out/"metrics.csv",metrics)
    verify(frozen)
    write(out/"historical_postflight.json",preflight())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("stage",choices=("prepare","predict","score"))
    args=parser.parse_args()
    globals()[args.stage](args.output)


if __name__=="__main__":
    main()
