import argparse
from .config import Config, get_default_max_new_token


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("true", "1", "yes"):
        return True
    if v.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def str2type_or_none(field_type):
    def converter(v):
        if v.lower() == "none":
            return None
        if field_type is bool:
            return str2bool(v)
        return field_type(v)

    return converter


def load_config() -> Config:
    config = Config()

    parser = argparse.ArgumentParser()

    # Add one argument for every Config field
    for name, field in config.__dataclass_fields__.items():
        field_type = field.type

        parser.add_argument(
            f"--{name}",
            type=str2type_or_none(field_type),
            default=argparse.SUPPRESS,
        )

    args, unknown = parser.parse_known_args()

    # Override defaults only for explicitly supplied arguments.
    # This allows "--arg None" to explicitly set a field to None.
    for key, value in vars(args).items():
        setattr(config, key, value)

    config.max_new_tokens = get_default_max_new_token(config.dataset)

    return config