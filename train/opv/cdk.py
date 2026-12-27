"""Regenerate CDK 2.13 path-8 fingerprints with a Java 17 runtime."""
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from .molecules import canonical

HERE = Path(__file__).resolve().parent
GROUPS = {
    "cdk": "org/openscience/cdk",
    "beam": "uk/ac/ebi/beam",
    "slf4j": "org/slf4j",
    "vecmath": "javax/vecmath",
    "ecj": "org/eclipse/jdt",
}


def dependencies():
    """Only public Java libraries are downloaded. Verify before running any jar."""
    cache = Path(os.environ.get("OPV_CDK_DIR", Path.home() / ".cache/opv-cdk/2.13"))
    cache.mkdir(parents=True, exist_ok=True)
    jars = []
    for line in (HERE / "cdk_checksums.txt").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        jar = cache / name
        artifact, version = jar.stem.rsplit("-", 1)
        group = GROUPS[artifact.split("-")[0]]
        if not jar.exists():
            url = f"https://repo.maven.apache.org/maven2/{group}/{artifact}/{version}/{name}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
            with TemporaryDirectory(dir=cache) as tmp:
                part = Path(tmp) / name
                part.write_bytes(data)
                part.replace(jar)
        if sha256(jar.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {jar}")
        if artifact == "ecj":
            compiler = str(jar)
        else:
            jars.append(str(jar))
    return compiler, os.pathsep.join(jars)


def cdk(rows):
    java = shutil.which("java")
    java_home = os.environ.get("OPV_JAVA_HOME") or os.environ.get("JAVA_HOME")
    if java_home:
        for name in ("java", "java.exe"):
            candidate = Path(java_home) / "bin" / name
            if candidate.is_file():
                java = str(candidate)
                break
    if java is None:
        raise RuntimeError(
            "CDK requires Java 17. Install it and add it to PATH, "
            "or set OPV_JAVA_HOME."
        )
    compiler, classpath = dependencies()
    smiles = canonical(rows)
    unique, lookup = np.unique(smiles.ravel(), return_inverse=True)
    with TemporaryDirectory() as tmp:
        subprocess.run([
            java, "-jar", compiler, "-17", "-proc:none", "-cp", classpath,
            "-d", tmp, str(HERE / "PathFingerprint.java"),
        ], check=True)
        result = subprocess.run([
            java, "-Xmx2g", "-cp", tmp + os.pathsep + classpath, "PathFingerprint",
        ], input="\n".join(unique) + "\n", stdout=subprocess.PIPE,
            text=True, encoding="utf-8", check=True)
    lines = result.stdout.splitlines()
    if len(lines) != len(unique) or any(len(line) != 1024 for line in lines):
        raise ValueError("Unexpected CDK fingerprint dimensions")
    bits = np.frombuffer("".join(lines).encode("ascii"), dtype=np.uint8) - 48
    if bits.max() > 1:
        raise ValueError("Non-binary CDK fingerprint")
    return bits.reshape(-1, 1024)[lookup].reshape(len(rows), 2048)
