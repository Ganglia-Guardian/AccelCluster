def pytest_addoption(parser):
    parser.addoption(
        "--video",
        action="store",
        default=None,
        help="Path to the original source video.",
    )
    parser.addoption(
        "--outputs-dir",
        action="store",
        default=None,
        help="Path to the directory containing cluster_*.mp4 outputs.",
    )
