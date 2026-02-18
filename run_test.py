import sys, os, traceback

conda_env = r"C:\Users\ben\miniforge3\envs\tpms"
# Add conda env paths to PATH for DLL loading
dll_dirs = [
    conda_env,
    os.path.join(conda_env, "Library", "bin"),
    os.path.join(conda_env, "Library", "lib"),
    os.path.join(conda_env, "Library", "mingw-w64", "bin"),
    os.path.join(conda_env, "Scripts"),
]
os.environ["PATH"] = ";".join(dll_dirs) + ";" + os.environ.get("PATH", "")
for d in dll_dirs:
    if os.path.isdir(d):
        os.add_dll_directory(d)

os.chdir(r"C:\Users\ben\documents\tpms")
sys.path.insert(0, r"C:\Users\ben\documents\tpms")

with open("test_output.txt", "w") as f:
    try:
        import numpy as np
        f.write(f"numpy {np.__version__} ok\n")
        f.flush()
        from OCC.Core.gp import gp_Pnt
        f.write("OCC ok\n")
        f.flush()
        # Redirect stdout/stderr for the test
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = f
        sys.stderr = f
        exec(compile(open("test_quad_mesh.py").read(), "test_quad_mesh.py", "exec"))
        sys.stdout, sys.stderr = old_out, old_err
        f.write("\ndone\n")
    except Exception:
        traceback.print_exc(file=f)
