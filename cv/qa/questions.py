"""Controlled French/English questions with explicit quoted operands."""
import re

from cv.contracts.normalization import label


OPERAND = r'["«]([^"»]+)["»](?:\s+(?:serie|série|series)\s+["«]([^"»]+)["»])?'
PATTERN = re.compile(OPERAND, re.IGNORECASE)
SINGLE = re.compile(r"(?:valeur(?: de)?|value(?: of)?|lookup)\s+" + OPERAND, re.IGNORECASE)
BINARY = re.compile(r"(comparaison|compare(?:r)?|différence|difference)\s+" + OPERAND +
                    r"\s+(?:et|and|moins|minus)\s+" + OPERAND, re.IGNORECASE)
AGGREGATE = re.compile(r"(maximum|max|minimum|min|somme|sum|total|moyenne|average|mean)"
                       r"(?:\s+(observé|observe|observed|observée))?(?:\s*:\s*(.+))?", re.IGNORECASE)
OPERATIONS = {"maximum":"maximum","max":"maximum","minimum":"minimum","min":"minimum",
              "somme":"sum","sum":"sum","total":"sum","moyenne":"mean","average":"mean","mean":"mean"}


def parse(question):
    body = question.strip().rstrip("?").strip()
    unit = None
    if match := re.search(r"\s*\[(?:unit|unité)=([a-zA-Z_]+)\]$",body,re.IGNORECASE):
        unit = match[1]
        body = body[:match.start()].rstrip()
    plan = {"intent":None,"operation":None,"scope":None,"operands":[],"expected_unit":unit,
            "entity_resolution":"not_attempted","ambiguous":False}

    def operands(groups):
        return [{"category":groups[i].strip(),"series":groups[i+1].strip() if groups[i+1] else None}
                for i in range(0,len(groups),2)]

    if match := SINGLE.fullmatch(body):
        plan.update(intent="lookup",scope="selected",operands=operands(match.groups()))
    elif match := BINARY.fullmatch(body):
        plan.update(intent="difference" if match[1].casefold().startswith("diff") else "compare",
                    scope="selected",operands=operands(match.groups()[1:]))
    elif match := AGGREGATE.fullmatch(body):
        plan.update(intent=OPERATIONS[match[1].casefold()],scope="observed" if match[2] else "chart")
        if match[3]:
            parts = [PATTERN.fullmatch(piece.strip()) for piece in match[3].split(";")]
            if match[2] or not all(parts):
                plan["ambiguous"] = True
            else:
                plan.update(scope="selected",operands=[operands(m.groups())[0] for m in parts])
    elif body.casefold() in ("résumé","resume","summary"):
        plan.update(intent="summary",scope="observed")
    elif re.match(r"^(valeur|value|lookup|comparaison|compare|diff[ée]rence|maximum|minimum|"
                  r"somme|sum|total|moyenne|average|mean)\b",body,re.IGNORECASE):
        plan["ambiguous"] = True
    plan["operation"] = plan["intent"]
    return plan


def identity(category, series):
    return label(category)["normalized"],label(series)["normalized"]
