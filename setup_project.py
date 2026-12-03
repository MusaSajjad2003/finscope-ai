from pathlib import Path

dirs = ["src/finscope", "app/pages", "data/raw", "data/processed",
        "scripts", "tests", "docs"]
for d in dirs:
    Path(d).mkdir(parents=True, exist_ok=True)

modules = ["config", "sec_client", "parse", "chunk", "financials",
           "sentiment", "retrieval", "divergence", "llm", "brief"]
files = (["src/finscope/__init__.py", "tests/__init__.py", "app/Home.py",
          "scripts/ingest.py", "scripts/build_all.py", "README.md"]
         + [f"src/finscope/{m}.py" for m in modules])
for f in files:
    Path(f).touch()

Path("requirements.txt").write_text(
    "requests\npandas\nnumpy\npython-dotenv\nbeautifulsoup4\n"
    "lxml\npyarrow\npytest\n")

Path(".gitignore").write_text(
    ".venv/\n__pycache__/\n.env\ndata/raw/\n.pytest_cache/\n")

Path(".env.example").write_text(
    "SEC_USER_AGENT=Musa Sajjad sp24-bds-039@isbstudent.comsats.edu.pk\n")

Path("conftest.py").write_text(
    "import sys\nfrom pathlib import Path\n"
    "sys.path.insert(0, str(Path(__file__).parent / 'src'))\n")

print("Project skeleton created.")