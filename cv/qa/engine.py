"""Reason over a validated Chart Data bundle with an explicit pilot admission review."""
from collections import Counter
from decimal import Decimal

from cv.contracts.validation import validate_chart
from .questions import identity, parse


def review_gate(bundle, review):
    chart, ev = bundle["chart_data"],bundle["cv_evidence"]
    geometry = (ev.get("geometry_diagnostics") or {}).get("class")
    if (chart["chart_type"] not in ("v_bar","h_bar") or chart["status"]=="unsupported" or
            geometry in ("stacked","stacked_candidate","diverging_unresolved","diverging")):
        return "unsupported_structure","structure_outside_pilot"
    if (not review or not ev.get("source_image_sha256") or
            review.get("image_sha256") != ev["source_image_sha256"] or not review.get("evidence")):
        return "abstained","structure_review_required"
    if review.get("structure") in ("stacked","diverging","other_unsupported"):
        return "unsupported_structure","reviewed_outside_pilot"
    if review.get("structure") not in ("simple","grouped") or geometry=="ambiguous_geometry":
        return "abstained","structure_ambiguous"
    return None,None


def cell_key(cell):
    return cell["category"]["normalized"],cell["series"]["normalized"]


def eligible(cell, proof, evidence, *, table):
    value = cell["value"]
    if cell["status"]!="extracted" or value["value"] is None:
        return "value_missing"
    if proof["identity_ambiguity"]:
        return "identity_ambiguous"
    if value["unit_status"]!="explicit":
        return "unit_not_explicit"
    if not table:
        fit, endpoint = evidence.get("calibration"),proof.get("endpoint_pixel")
        if not fit or not fit.get("ticks") or endpoint is None or not proof["numeric_lookup_eligible"]:
            return "calibration_or_cell_ineligible"
        transport = evidence.get("unit_transport") or {}
        if any(transport.get(flag) for flag in ("mixed_tick_magnitude","conflicting_scale","unresolved_rate")):
            return "scale_or_rate_unresolved"
        ticks = [tick["position"] for tick in fit["ticks"]]
        low, high = min(ticks),max(ticks)
        margin = max(8,(high-low)*.12)
        if len(set(ticks))<3 or not low-margin <= endpoint <= high+margin:
            return "calibration_domain_insufficient"
        expected = fit["slope"]*endpoint+fit["intercept"]
        if not isinstance(value["raw"], (float,int)) or abs(expected-value["raw"]) > 1e-8*max(1,abs(expected)):
            return "calibration_value_mismatch"
    return None


def answer(question, bundle, review=None, *, table=False):
    chart,evidence = bundle["chart_data"],bundle["cv_evidence"]
    validate_chart(chart)
    plan = parse(question)
    review = review or {}
    cells,proofs = chart["cells"],evidence["cells"]
    if len(cells)!=len(proofs) or any(p["cell_index"]!=i for i,p in enumerate(proofs)):
        raise ValueError("Cell evidence mapping is inconsistent")
    keys = [cell_key(cell) for cell in cells]
    index_counts = Counter(keys)
    result = {"question":question,"chart_id":chart["chart_id"],"plan":plan,"status":None,"text":None,
              "result":None,"unit":None,"sources":[],"limits":[],"reason":None,"backend":"rules_v1",
              "structure_evidence":review.get("evidence"),"mode":"reference_table" if table else "cv"}

    def stop(status, reason):
        result.update(status=status,reason=reason,text="Abstention — "+reason)
        return result

    if plan["ambiguous"]:
        return stop("ambiguous_question","question_syntax_ambiguous")
    if not plan["intent"]:
        return stop("unsupported_operation","operation_not_supported")
    status, reason = review_gate(bundle,review)
    if status:
        return stop(status,reason)
    chosen = []
    if plan["scope"]=="selected":
        for operand in plan["operands"]:
            category, series = identity(operand["category"],operand["series"])
            matches = [i for i,(c,s) in enumerate(keys) if c==category and (series is None or s==series)]
            if not matches:
                if review["structure"]=="grouped" and any(c==category and s is None for c,s in keys):
                    plan.update(entity_resolution="ambiguous",ambiguous=True)
                    return stop("ambiguous_question","series_not_resolved")
                plan["entity_resolution"]="unresolved"
                return stop("insufficient_data","entity_not_observed")
            if len(matches)!=1 or (review["structure"]=="grouped" and series is None) or index_counts[keys[matches[0]]]>1:
                plan.update(entity_resolution="ambiguous",ambiguous=True)
                return stop("ambiguous_question","identity_not_unique")
            chosen.extend(matches)
        if len(set(chosen))!=len(chosen):
            return stop("ambiguous_question","repeated_operand")
    else:
        chosen = list(range(len(cells)))
    plan["resolved_cells"] = chosen
    plan["entity_resolution"] = "resolved"
    if plan["scope"]=="chart":
        manifest = review.get("visible_identities")
        if (not manifest or chart["status"]!="success" or Counter(keys)!=Counter(
                identity(item["category"],item.get("series")) for item in manifest)
                or any(n!=1 for n in index_counts.values())):
            return stop("insufficient_data","completeness_not_established")
    if plan["intent"]=="summary":
        names = list(dict.fromkeys(cell["category"]["raw"] for cell in cells if cell["category"]["raw"]))
        if not names:
            return stop("insufficient_data","no_observed_categories")
        result.update(status="partial_answer",text="Catégories observées — "+", ".join(names),
                      sources=[{"cell_index":i,"category":cell["category"]["raw"],
                                "geometry":cell["geometry"],"provenance":cell["provenance"]}
                               for i,cell in enumerate(cells) if cell["category"]["raw"]],
                      limits=["observed_categories_only"])
        return result
    valid = []
    for i in chosen:
        issue = ("identity_ambiguous" if index_counts[keys[i]]!=1 or
                 (review["structure"]=="grouped" and keys[i][1] is None)
                 else eligible(cells[i],proofs[i],evidence,table=table))
        if issue and plan["scope"]!="observed":
            return stop("insufficient_data",issue)
        if not issue:
            valid.append(i)
    if not valid:
        return stop("insufficient_data","no_eligible_cells")
    units = {cells[i]["value"]["unit"] for i in valid}
    if len(units)!=1 or plan["expected_unit"] and plan["expected_unit"] not in units:
        return stop("insufficient_data","incompatible_units")
    scale_basis = {cells[i]["value"]["multiplier"] for i in valid}
    if len(scale_basis)>1:
        return stop("insufficient_data","incompatible_scale_evidence")
    unit = next(iter(units))
    values = [Decimal(str(cells[i]["value"]["value"])) for i in valid]
    intent = plan["intent"]
    comparison = None
    if intent=="compare":
        comparison = "equal" if values[0]==values[1] else "first_greater" if values[0]>values[1] else "second_greater"
        number = None
        names = [cells[i]["category"]["raw"] + (f' [{cells[i]["series"]["raw"]}]'
                 if cells[i]["series"]["raw"] else "") for i in valid]
        operator = {"equal":"=","first_greater":">","second_greater":"<"}[comparison]
        text = f"{names[0]} {operator} {names[1]}"
    else:
        operations = {"lookup":lambda:values[0],"difference":lambda:values[0]-values[1],
                      "maximum":lambda:max(values),"minimum":lambda:min(values),
                      "sum":lambda:sum(values),"mean":lambda:sum(values)/len(values)}
        exact = operations[intent]()
        number = float(exact)
        from math import isfinite
        if not isfinite(number):
            return stop("insufficient_data","numeric_overflow")
        text = f"{exact:.12g} {unit}"
    observed = plan["scope"]=="observed"
    if observed:
        text = "Valeurs observées admissibles — "+text
    result.update(status="partial_answer" if observed else "answered",result=number,unit=unit,comparison=comparison,
                  text=text,limits=["observed_eligible_values_only"] if observed else [],
                  sources=[{"cell_index":i,**cells[i],"cv_proof":proofs[i]} for i in valid])
    return result
