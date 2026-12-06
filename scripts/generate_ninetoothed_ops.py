import argparse
import hashlib
import importlib.util
import pathlib
import shutil
import sys

_PROJECT_DIR = pathlib.Path(__file__).resolve().parents[1]
_OPS_DIR = _PROJECT_DIR / "src" / "ninetoothed" / "ops"


def _op_fingerprint(op_dir):
    digest = hashlib.sha256()
    for path in sorted(op_dir.rglob("*.py")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(op_dir)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _find_op_modules():
    return {
        path.parent.name: path
        for path in sorted(_OPS_DIR.glob("*/build.py"))
        if path.is_file()
    }


def _build_manifest(output_dir):
    return sorted(
        str(path)
        for path in pathlib.Path(output_dir).rglob("*.cpp")
        if not path.name.endswith(".tmp.cpp")
    )


def _write_cmake_manifest(output_dir, sources):
    manifest_path = pathlib.Path(output_dir) / "manifest.cmake"
    lines = ["set(INFINI_OPS_NINETOOTHED_SOURCES"]
    lines.extend(f'    "{source}"' for source in sources)
    lines.append(")")
    lines.append("")
    lines.append(f'set(INFINI_OPS_NINETOOTHED_INCLUDE_DIRS "{output_dir}")')
    lines.append("")
    manifest_path.write_text("\n".join(lines) + "\n")


def _load_op_module(op):
    path = _find_op_modules()[op]
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def generate(ops, *, output_dir):
    op_modules = _find_op_modules()
    unknown_ops = tuple(op for op in ops if op not in op_modules)

    if unknown_ops:
        raise ValueError(f"unsupported NineToothed ops: {', '.join(unknown_ops)}")

    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale op subdirectories not in the requested op set.
    requested = set(ops)
    for child in output_dir.iterdir():
        if child.is_dir() and child.name not in requested:
            shutil.rmtree(child, ignore_errors=True)

    for op in ops:
        op_out = output_dir / op
        stamp_file = op_out / ".build_stamp"
        expected_stamp = _op_fingerprint(_OPS_DIR / op)
        has_sources = op_out.is_dir() and any(
            p.suffix == ".cpp" and not p.name.endswith(".tmp.cpp")
            for p in op_out.rglob("*.cpp")
        )
        if has_sources and stamp_file.is_file() and stamp_file.read_text().strip() == expected_stamp:
            print(f"[NineToothed] Reusing cached AOT sources for '{op}'", flush=True)
            continue

        shutil.rmtree(op_out, ignore_errors=True)
        print(f"[NineToothed] Generating AOT sources for '{op}'...", flush=True)
        module = _load_op_module(op)
        module.build(output_dir)
        op_out.mkdir(parents=True, exist_ok=True)
        stamp_file.write_text(expected_stamp + "\n")

    sources = _build_manifest(output_dir)
    _write_cmake_manifest(output_dir, sources)

    return sources


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate NineToothed operator sources for InfiniOps."
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ops", nargs="+", default=tuple(_find_op_modules()))

    return parser.parse_args()


def main():
    args = _parse_args()
    generate(args.ops, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
