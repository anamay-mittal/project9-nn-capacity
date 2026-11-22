"""Restore unchanged source charts and their genuine XLSX parts after PPTX import.

The Artifact Tool importer retains chart references but currently drops their
workbooks. This repair preserves original parts; it never invents formula data.
"""
import argparse
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from pathlib import Path
import posixpath
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

C = "http://schemas.openxmlformats.org/drawingml/2006/chart"
R = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"


def signature(blob):
    tree = ET.fromstring(blob)
    values = []
    for node in tree.iter(f"{{{C}}}v"):
        try:
            value = Decimal(node.text)
        except (InvalidOperation, TypeError):
            value = node.text
        values.append(value)
    return [node.text for node in tree.iter(f"{{{C}}}f")], values


def restore(source, candidate, output):
    source, candidate, output = map(Path, (source, candidate, output))
    if output.exists() or output.resolve() in (source.resolve(), candidate.resolve()):
        raise ValueError("Use a new repair output; preserve source and candidate")
    with ZipFile(source) as saved, ZipFile(candidate) as imported:
        parts = {name: imported.read(name) for name in imported.namelist()}
        copied = set()
        charts = [name for name in saved.namelist() if name.endswith(".xml") and "/charts/" in name
                  and ET.fromstring(saved.read(name)).tag == f"{{{C}}}chartSpace"]
        if not charts:
            raise ValueError("Source has no native charts")
        for chart in charts:
            original = saved.read(chart)
            if chart not in parts or signature(original) != signature(parts[chart]):
                raise ValueError(f"Imported chart data/formulas changed; refusing to attach source workbook: {chart}")
            directory, name = posixpath.split(chart)
            rel = f"{directory}/_rels/{name}.rels"
            if rel not in saved.namelist():
                raise ValueError(f"Source chart lacks its workbook relationship: {chart}")
            relationships = ET.fromstring(saved.read(rel))
            for relationship in relationships:
                if relationship.get("TargetMode") == "External":
                    raise ValueError("External chart sources are not supported by this local repair")
                target = posixpath.normpath(posixpath.join(directory, relationship.attrib["Target"]))
                if target.startswith("../") or target not in saved.namelist():
                    raise ValueError("Unresolved source chart relationship")
                parts[target] = saved.read(target)
                copied.add(target)
            # Exact chart/relationship bytes preserve styles and original references too.
            parts[chart], parts[rel] = original, saved.read(rel)
            copied.update((chart, rel))
        content_types = ET.fromstring(parts["[Content_Types].xml"])
        source_types = ET.fromstring(saved.read("[Content_Types].xml"))
        keys = {(node.tag, node.get("Extension") or node.get("PartName")) for node in content_types}
        extensions = {name.rsplit(".", 1)[-1] for name in copied}
        for node in source_types:
            relevant = (node.get("PartName", "").lstrip("/") in copied
                        or node.get("Extension") in extensions)
            key = (node.tag, node.get("Extension") or node.get("PartName"))
            if relevant and key not in keys:
                content_types.append(deepcopy(node))
                keys.add(key)
        ET.register_namespace("", CT)
        parts["[Content_Types].xml"] = ET.tostring(content_types, encoding="utf-8", xml_declaration=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as result:
        for name, blob in parts.items():
            result.writestr(name, blob)
    return len(charts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("candidate")
    parser.add_argument("output")
    args = parser.parse_args()
    print(f"Preserved {restore(args.source, args.candidate, args.output)} original chart workbooks")
