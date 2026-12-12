"""Build the offline Android application on Windows using local tools only."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


APP = Path(__file__).resolve().parent
ROOT = APP.parent
OUT = ROOT / "build" / "android"
NATIVE = ROOT / "build" / "native"
VENDOR = ROOT / ".deps" / "llama-b13171" / "lib"
LOCAL = ROOT / ".local"
MIN_API = 28
KEY_ALIAS = "codebook-debug"
PASS_ENV = "CODEBOOK_DEBUG_STOREPASS"
LIBS = (
    NATIVE / "libggml-base.so",
    NATIVE / "libsession.so",
    VENDOR / "libggml-cpu.so",
    VENDOR / "libggml-opencl.so",
    VENDOR / "libggml-htp-v73.so",
    VENDOR / "libggml-hexagon.so",
    VENDOR / "libggml-rpc.so",
    VENDOR / "libggml.so",
    VENDOR / "libllama.so",
    VENDOR / "libmtmd.so",
)


def configured_path(name: str) -> Path:
    value = os.environ.get(name, "").strip().strip('"')
    if not value:
        raise ValueError(f"Set {name} before running the build.")
    return Path(value).resolve()


def require_files(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing build inputs\n" + "\n".join(missing))


def check_native(libs=None) -> None:
    if libs is None:
        libs = LIBS
    require_files(*libs)
    for path in libs:
        with path.open("rb") as handle:
            header = handle.read(20)
        # The accelerator firmware runs on Hexagon, not on the Android host.
        bits, machine = (1, 164) if path.name == "libggml-htp-v73.so" else (2, 183)
        if (len(header) != 20 or header[:6] != b"\x7fELF" + bytes((bits, 1))
                or int.from_bytes(header[18:20], "little") != machine):
            raise ValueError(f"Unexpected native binary format or architecture in {path}")


def run(*args, env=None) -> None:
    subprocess.run([str(a) for a in args], cwd=APP, check=True, env=env)


def compile_java(java: Path, tools: Path, platform: Path, tmp: Path) -> tuple[Path, Path]:
    generated, classes = tmp / "generated", tmp / "classes"
    generated.mkdir()
    classes.mkdir()
    resources, base = tmp / "resources.zip", tmp / "base.apk"
    aapt2 = tools / "aapt2.exe"
    assets = tmp / "assets"
    shutil.copytree(APP / "assets", assets)
    if (assets / "limits.bin").exists():
        raise ValueError("Keep the debug verifier in .local only.")
    verifier = LOCAL / "limits.bin"
    if verifier.exists():
        if verifier.stat().st_size != 48 or not verifier.is_file():
            raise ValueError("Invalid experimental settings verifier.")
        shutil.copyfile(verifier, assets / "limits.bin")
    run(aapt2, "compile", "--dir", "res", "-o", resources)
    run(aapt2, "link", "-I", platform, "--manifest", "AndroidManifest.xml",
        "--java", generated, "-A", assets, "-o", base, resources)
    sources = sorted((APP / "src").rglob("*.java")) + sorted(generated.rglob("*.java"))
    run(java / "javac.exe", "-source", "8", "-target", "8", "-Xlint:-options",
        "-encoding", "UTF-8", "-classpath", platform, "-d", classes, *sources)
    return classes, base


def test_java(java: Path, platform: Path, classes: Path, tmp: Path) -> None:
    tests = tmp / "tests"
    tests.mkdir()
    cp = os.pathsep.join(map(str, (classes, platform)))
    sources = sorted((APP / "tests").rglob("*Test.java"))
    if not sources:
        raise FileNotFoundError("Missing Java tests.")
    run(java / "javac.exe", "-source", "8", "-target", "8", "-Xlint:-options",
        "-encoding", "UTF-8", "-classpath", cp, "-d", tests, *sources)
    for source in sources:
        name = ".".join(source.relative_to(APP / "tests").with_suffix("").parts)
        run(java / "java.exe", "-ea", "-classpath", str(tests) + os.pathsep + cp, name)


def debug_key(java: Path) -> tuple[Path, dict[str, str]]:
    LOCAL.mkdir(exist_ok=True)
    key = LOCAL / "codebook-debug.p12"
    password = LOCAL / "codebook-debug.pass"
    if key.exists() != password.exists():
        raise ValueError("The local debug key and its password file must be kept together.")
    env = os.environ.copy()
    if not key.exists():
        # Keep credentials local, separate from the build output and command line.
        with TemporaryDirectory(dir=LOCAL) as temporary:
            fresh_key = Path(temporary) / key.name
            env[PASS_ENV] = secrets.token_hex(32)
            run(java / "keytool.exe", "-genkeypair", "-noprompt", "-keystore", fresh_key,
                "-storetype", "PKCS12", "-alias", KEY_ALIAS, "-keyalg", "RSA",
                "-keysize", "3072", "-validity", "10000", "-dname", "CN=Codebook Debug",
                "-storepass:env", PASS_ENV, env=env)
            with password.open("x", encoding="ascii") as stream:
                stream.write(env[PASS_ENV])
            fresh_key.rename(key)
    else:
        env[PASS_ENV] = password.read_text(encoding="ascii").strip()
        if not env[PASS_ENV]:
            raise ValueError("The local debug password file is empty.")
    return key, env


def package(java: Path, tools: Path, platform: Path, classes: Path, base: Path, tmp: Path, libs=None) -> None:
    if libs is None:
        libs = LIBS
    archive = tmp / "app.jar"
    run(java / "jar.exe", "cf", archive, "-C", classes, ".")
    run(java / "java.exe", "-cp", tools / "lib" / "d8.jar", "com.android.tools.r8.D8",
        "--min-api", MIN_API, "--lib", platform, "--output", tmp, archive)
    require_files(tmp / "classes.dex")
    with ZipFile(base, "a", compression=ZIP_DEFLATED, compresslevel=2) as apk:
        for dex in sorted(tmp.glob("classes*.dex")):
            apk.write(dex, dex.name)
        for lib in libs:
            apk.write(lib, "lib/arm64-v8a/" + lib.name)
    aligned = tmp / "aligned.apk"
    signed = tmp / "codebook.apk"
    run(tools / "zipalign.exe", "-f", "4", base, aligned)
    key, env = debug_key(java)
    signer = (java / "java.exe", "-jar", tools / "lib" / "apksigner.jar")
    run(*signer, "sign", "--ks", key, "--ks-key-alias", KEY_ALIAS,
        "--ks-pass", "env:" + PASS_ENV, "--out", signed, aligned, env=env)
    run(*signer, "verify", "--verbose", signed)
    run(tools / "aapt2.exe", "dump", "permissions", signed)
    destination = OUT / signed.name
    signed.replace(destination)
    print("Built", destination.relative_to(ROOT))
    print("SHA-256", hashlib.sha256(destination.read_bytes()).hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flash", action="store_true", help="Include the independently linked two-shard runtime.")
    parser.add_argument("--test", action="store_true",
                        help="Compile and run the Java tests without native libraries or signing.")
    args = parser.parse_args()
    libs = LIBS + ((NATIVE / "libsession-flash.so", NATIVE / "libllama-flash.so") if args.flash else ())
    java = configured_path("JAVA_HOME") / "bin"
    tools = configured_path("ANDROID_BUILD_TOOLS")
    platform = configured_path("ANDROID_JAR")
    require_files(java / "java.exe", java / "javac.exe", tools / "aapt2.exe", platform)
    if not args.test:
        require_files(java / "jar.exe", java / "keytool.exe", tools / "lib" / "d8.jar",
                      tools / "lib" / "apksigner.jar", tools / "zipalign.exe")
        check_native(libs)
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="compile-", dir=OUT) as directory:
        tmp = Path(directory)
        classes, base = compile_java(java, tools, platform, tmp)
        if args.test:
            test_java(java, platform, classes, tmp)
        else:
            package(java, tools, platform, classes, base, tmp, libs)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Build failed. {error}")
