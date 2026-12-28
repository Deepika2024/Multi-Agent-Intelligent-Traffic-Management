"""Make ONE shareable ZIP from this package plus the exact verified Drive checkpoint."""
import argparse, hashlib, json, zipfile
from pathlib import Path

def attach(package, weights, output):
    package, weights, output = map(Path, (package, weights, output))
    if output.resolve() in (package.resolve(), weights.resolve()):
        raise ValueError("Create a different output file.")
    with zipfile.ZipFile(package) as src:
        if src.testzip() is not None:
            raise ValueError("Invalid input ZIP.")
        ref = json.loads(src.read("artifacts/perception/model_reference.json"))
        data = weights.read_bytes()
        if hashlib.sha256(data).hexdigest() != ref["sha256"]:
            raise ValueError("Wrong YOLO checkpoint; expected SHA-256 differs.")
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as dest:
            for info in src.infolist():
                if info.filename != "checkpoints/best.pt":
                    dest.writestr(info, src.read(info.filename))
            dest.writestr("checkpoints/best.pt", data)
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        assert hashlib.sha256(z.read("checkpoints/best.pt")).hexdigest() == ref["sha256"]
    print("Verified YOLO checkpoint attached:", output)
    return output

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",required=True)
    p.add_argument("--weights",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    attach(a.package,a.weights,a.output)
