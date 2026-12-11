"""The jinjarope entry point registers agentpool's filters without importing agentpool."""

from pathlib import Path
import subprocess
import sys
import tomllib

import jinjarope
from jinjarope.compat import _PassArg


ROOT = Path(__file__).parent.parent
EXPECTED_FILTERS = {
    "run_agent",
    "run_agent_sync",
    "pick_one",
    "get_structured",
    "get_structured_multiple",
    "example_files",
    "config_fields_table",
    "config_union_table",
    "cli_command_table",
    "toolset_tools_table",
}


def test_entry_point_targets_the_light_module():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    entry = pyproject["project"]["entry-points"]["jinjarope.environment"]["agentpool"]
    assert entry == "agentpool_jinja:setup_env"


def test_setup_env_does_not_import_agentpool():
    code = (
        "import sys, jinjarope, agentpool_jinja\n"
        "env = jinjarope.Environment()\n"
        "agentpool_jinja.setup_env(env)\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] == 'agentpool')\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_filters_resolve_on_first_use():
    from pydantic import BaseModel, Field

    import agentpool_jinja

    class Example(BaseModel):
        name: str = Field(description="The name.")

    env = jinjarope.Environment()
    agentpool_jinja.setup_env(env)
    assert set(env.filters) >= EXPECTED_FILTERS
    files_filter = env.filters["example_files"]
    assert getattr(files_filter, "jinja_pass_arg", None) is _PassArg.ENVIRONMENT
    table = env.from_string("{{ model | config_fields_table }}").render(model=Example)
    assert "The name." in table
    assert env.globals["agent"].from_callback  # The Agent class, behind the lazy global


def test_example_files_shows_each_file_in_a_tab():
    from types import SimpleNamespace

    from agentpool.jinja_filters import example_files

    files = ["docs/examples/round_robin/main.py", "docs/examples/round_robin/config.yml"]
    markdown = example_files(SimpleNamespace(node=None), [ROOT / f for f in files])
    assert '===! "main.py"' in markdown  # first tab selected
    assert '=== "config.yml"' in markdown
    assert (ROOT / files[0]).read_text().splitlines()[0] in markdown
