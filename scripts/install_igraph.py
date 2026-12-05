import os
import subprocess

def build_igraph():
    install_dir_name = "installed"
    install_dir = os.path.join(os.getcwd(), install_dir_name)
    if os.path.exists(install_dir):
        return install_dir

    version = "1.0.1"
    expected = "969f2d7d22f67e788d8638c9a8c96615f50d7819c08978b3ef4a787bb6daa96c"
    if not os.path.exists("extern"):
        os.mkdir("extern")

    src_dir = os.path.join("extern", "igraph-" + version)
    if not os.path.exists(src_dir):
        tarball = os.path.join("extern", "igraph-" + version + ".tar.gz")
        if not os.path.exists(tarball):
            import urllib.request
            target_url = "https://github.com/igraph/igraph/releases/download/" + version + "/igraph-" + version + ".tar.gz"
            urllib.request.urlretrieve(target_url, tarball)

            import hashlib
            with open(tarball, "rb") as f:
                digest = hashlib.file_digest(f, "sha256")
            observed = digest.hexdigest()
            if observed != expected:
                os.remove(tarball)
                raise ValueError("failed to match hash for igraph tarball (got '" + observed + "')")
    
        import tarfile
        with tarfile.open(tarball, "r") as tf:
            tf.extractall("extern")

    build_dir = os.path.join("extern", "build-" + version)
    os.mkdir(install_dir_name)

    cmd = [
        "cmake",
        "-S", src_dir,
        "-B", build_dir,
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        "-DIGRAPH_WARNINGS_AS_ERRORS=OFF",
        "-DCMAKE_INSTALL_PREFIX=" + install_dir,
        "-DIGRAPH_USE_INTERNAL_GMP=ON",
        "-DIGRAPH_USE_INTERNAL_BLAS=ON",
        "-DIGRAPH_USE_INTERNAL_LAPACK=ON",
        "-DIGRAPH_USE_INTERNAL_ARPACK=ON",
        "-DIGRAPH_USE_INTERNAL_GLPK=ON",
        "-DIGRAPH_USE_INTERNAL_GMP=ON",
        "-DIGRAPH_USE_INTERNAL_PLFIT=ON",
        "-DIGRAPH_ENABLE_LTO=ON",
        "-DIGRAPH_OPENMP_SUPPORT=OFF",
    ]
    if os.name != "nt":
        cmd.append("-DCMAKE_BUILD_TYPE=Release")
    subprocess.run(cmd, check=True)

    cmd = ['cmake', '--build', build_dir]
    if os.name == "nt":
        cmd += ["--config", "Release"]
    subprocess.run(cmd, check=True)

    cmd = ['cmake', '--install', build_dir]
    subprocess.run(cmd, check=True)
    return install_dir


if __name__ == "__main__":
    print(build_igraph())
