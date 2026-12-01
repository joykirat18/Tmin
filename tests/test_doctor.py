"""The preflight, and the failure it exists to catch.

A card can be present, idle and reporting free memory while refusing to hold a
tensor. `nvidia-smi` calls it healthy, so a preflight that counts devices passes
and the run dies later as something else entirely -- a server that will not
start, an NCCL error, a tensor-parallel worker that "sees one device". One such
card here masqueraded as all three in turn before anyone tried to allocate on it.
"""

from terminal_agents_rl import cli


def describe_reporting_which_cards_are_usable():
    def it_names_a_card_that_cannot_allocate(monkeypatch):
        _fake_cards(monkeypatch, free={0: 40.0, 1: 40.0}, works={0: True, 1: False})
        healthy, detail = cli._check_gpu()
        assert healthy
        assert "UNUSABLE" in detail and "[1]" in detail

    def it_does_not_trust_reported_free_memory_alone(monkeypatch):
        """The dead card reported 40 GB free, which is why counting was not enough."""
        _fake_cards(monkeypatch, free={0: 40.0, 1: 40.0}, works={0: True, 1: False})
        _, detail = cli._check_gpu()
        assert "1 free to train on: [0]" in detail

    def it_survives_a_card_that_cannot_even_be_queried(monkeypatch):
        """`mem_get_info` on the failed card raised rather than returning a number.

        The preflight has to answer, not crash: a doctor that dies on a broken
        card tells you less than one that names it.
        """
        _fake_cards(monkeypatch, free={0: 40.0, 1: None}, works={0: True, 1: False})
        healthy, detail = cli._check_gpu()
        assert healthy
        assert "UNUSABLE" in detail

    def it_separates_a_busy_card_from_a_broken_one(monkeypatch):
        """A card someone else is training on is not a fault, and says so."""
        _fake_cards(monkeypatch, free={0: 40.0, 1: 2.0}, works={0: True, 1: True})
        _, detail = cli._check_gpu()
        assert "in use: [1]" in detail
        assert "UNUSABLE" not in detail

    def it_fails_when_no_card_is_usable(monkeypatch):
        _fake_cards(monkeypatch, free={0: 40.0}, works={0: False})
        healthy, _ = cli._check_gpu()
        assert not healthy


def _fake_cards(monkeypatch, free: dict, works: dict, leaked: list | None = None) -> None:
    """Stand in for a machine with the given cards, without needing any.

    `leaked` defaults to none rather than to whatever this machine happens to be
    holding, so the cases below describe their own card and not the box.
    """
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(free))
    monkeypatch.setattr(cli, "_free_gb", lambda index: free[index])
    monkeypatch.setattr(cli, "_card_works", lambda index: works[index])
    monkeypatch.setattr(cli, "_leaked_contexts", lambda: leaked or [])


def describe_a_card_that_cannot_allocate():
    """Telling a leaked context apart from a broken card.

    Both look identical from inside a container -- the card reports itself idle
    and refuses every allocation -- but one is fixed by a reset on the host and
    the other is not, and resetting a GPU on a shared box is not something to
    guess at.
    """

    def it_names_the_cards_whose_context_outlived_its_process(monkeypatch):
        queries = {
            "--query-compute-apps=gpu_uuid,pid": [
                "GPU-aaa, [N/A]",  # killed with SIGKILL; the context stayed
                "GPU-bbb, 12345",  # a live process, and none of our business
            ],
            "--query-gpu=index,gpu_uuid": ["0, GPU-aaa", "1, GPU-bbb", "2, GPU-ccc"],
        }
        monkeypatch.setattr(cli, "_nvidia_smi", lambda args: queries[args[0]])
        assert cli._leaked_contexts() == [0]

    def it_finds_nothing_when_every_context_has_an_owner(monkeypatch):
        monkeypatch.setattr(
            cli, "_nvidia_smi", lambda args: ["GPU-bbb, 12345"] if "apps" in args[0] else []
        )
        assert cli._leaked_contexts() == []

    def it_stays_quiet_where_nvidia_smi_cannot_be_run(monkeypatch):
        """A laptop, or a container without the tool. Not an error."""
        monkeypatch.setattr(cli, "_nvidia_smi", lambda args: None)
        assert cli._leaked_contexts() == []

    def it_tells_the_doctor_how_to_clear_them(monkeypatch):
        """The call site, not just the helper.

        A remedy computed and never printed is the failure this repository keeps
        repeating: reporting the leak is the whole point of detecting it.
        """
        _fake_cards(
            monkeypatch,
            free={0: 40.0, 1: 40.0, 2: 40.0},
            works={0: True, 1: False, 2: False},
            leaked=[1, 2],
        )
        healthy, detail = cli._check_gpu()
        assert healthy, "card 0 still works, so the run is not blocked"
        assert "nvidia-smi -i 1,2 -r" in detail

    def it_leaves_out_a_leaked_card_that_still_allocates(monkeypatch):
        """A reset costs whoever else is on that card, so it is only offered
        for a card the leak has actually taken out of service."""
        _fake_cards(
            monkeypatch,
            free={0: 40.0, 1: 40.0},
            works={0: True, 1: False},
            leaked=[0, 1],  # card 0 leaked too, but still works
        )
        _, detail = cli._check_gpu()
        assert "nvidia-smi -i 1 -r" in detail

    def it_counts_the_cards_once(monkeypatch):
        """`device_count()` is not stable on a box with a card in this state --
        it has answered 8, 7 and 5 within a minute -- so a report that asks
        twice contradicts itself about how many cards it just classified."""
        import torch

        _fake_cards(monkeypatch, free={0: 40.0, 1: 40.0}, works={0: True, 1: True})
        answers = iter([2, 99])
        monkeypatch.setattr(torch.cuda, "device_count", lambda: next(answers))
        _, detail = cli._check_gpu()
        assert detail.startswith("2 visible")

    def it_does_not_offer_a_reset_for_a_card_that_is_merely_faulty(monkeypatch):
        """A reset on a shared box is not free, and a faulty card will not heal."""
        _fake_cards(monkeypatch, free={0: 40.0, 1: 40.0}, works={0: True, 1: False}, leaked=[])
        _, detail = cli._check_gpu()
        assert "UNUSABLE" in detail
        assert "nvidia-smi" not in detail
