"""YAML configuration loader with command-line overrides."""

import os
import sys
import argparse

import yaml


def _is_mapping(obj):
    return isinstance(obj, dict)


def deep_get(cfg, dotted_key):
    node = cfg
    for part in dotted_key.split('.'):
        if not _is_mapping(node) or part not in node:
            return False, None
        node = node[part]
    return True, node


def deep_set(cfg, dotted_key, value):
    parts = dotted_key.split('.')
    node = cfg
    for part in parts[:-1]:
        if part not in node or not _is_mapping(node[part]):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value
    return True


def set_flat_key(cfg, key, value):
    if key in cfg:
        cfg[key] = value
        return True
    ok, _ = deep_get(cfg, key)
    if ok:
        return deep_set(cfg, key, value)
    matches = []

    def _walk(node):
        if _is_mapping(node):
            for k, v in node.items():
                if k == key:
                    matches.append((node, k))
                _walk(v)

    _walk(cfg)
    if len(matches) == 1:
        node, k = matches[0]
        node[k] = value
        return True
    return False


def _coerce(src_value, text):
    if src_value is None:
        low = text.strip().lower()
        if low in ('true', 'false'):
            return low == 'true'
        try:
            return int(text)
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return text
    if isinstance(src_value, bool):
        return text.strip().lower() in ('true', '1', 'yes', 'y', 'on')
    if isinstance(src_value, int):
        return int(text)
    if isinstance(src_value, float):
        return float(text)
    if isinstance(src_value, (list, tuple)):
        if isinstance(text, list):
            items = text
        else:
            items = str(text).replace(',', ' ').split()
        out = []
        for it in items:
            try:
                out.append(int(it))
            except ValueError:
                try:
                    out.append(float(it))
                except ValueError:
                    out.append(it)
        return out
    return text


class Config(object):
    def __init__(self, data):
        self._data = data if _is_mapping(data) else {}

    def __getattr__(self, item):
        if item.startswith('_'):
            return object.__getattribute__(self, item)
        data = object.__getattribute__(self, '_data')
        if item in data:
            value = data[item]
            if _is_mapping(value):
                return Config(value)
            if isinstance(value, list):
                return [Config(v) if _is_mapping(v) else v for v in value]
            return value
        raise AttributeError("Config item '%s' not found. Available top-level keys: %s"
                             % (item, list(data.keys())))

    def get(self, key, default=None):
        if key in self._data:
            value = self._data[key]
            return Config(value) if _is_mapping(value) else value
        return default

    def dump(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(self._data, f, allow_unicode=True, sort_keys=False,
                           default_flow_style=False)

    def pprint(self, title='Configuration'):
        lines = ['=' * 60, title, '-' * 60]
        _pretty(lines, self._data, prefix='')
        lines.append('=' * 60)
        return '\n'.join(lines)


def _pretty(lines, node, prefix):
    for k, v in node.items():
        if _is_mapping(v):
            lines.append('%s%s:' % (prefix, k))
            _pretty(lines, v, prefix + '  ')
        else:
            lines.append('%s%s: %s' % (prefix, k, v))


def _build_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--config', type=str, default=None,
                   help='Path to the YAML configuration file (default: configs/<section>.yaml)')
    p.add_argument('--dump_config', type=str, default=None,
                   help='Write the resolved configuration to this path')
    return p


def _collect_cli_overrides(argv, known_flags):
    overrides = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if not tok.startswith('--'):
            i += 1
            continue
        body = tok[2:]
        key, eq, inline = body.partition('=')
        if key in known_flags:
            i += 1
            continue
        if eq:
            overrides.append((key, [inline]))
            i += 1
            continue
        vals = []
        while i + 1 < len(argv) and not argv[i + 1].startswith('--'):
            vals.append(argv[i + 1])
            i += 1
        if not vals:
            vals = ['__BOOL_TRUE__']
        overrides.append((key, vals))
        i += 1
    return overrides


def _load_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError('Top-level YAML content must be a mapping: %s' % path)
    return raw


def load_config(section, description=''):
    """Load configs/<section>.yaml and apply command-line overrides."""
    parser = _build_parser(description)
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use, e.g. cuda:0 or cpu (default: auto)')
    argv = sys.argv[1:]
    args, _ = parser.parse_known_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    if args.config:
        cfg_path = args.config
    else:
        cfg_path = os.path.join(here, 'configs', '%s.yaml' % section)
    if not os.path.exists(cfg_path):
        raise FileNotFoundError('Configuration file not found: %s' % cfg_path)

    merged = _load_yaml(cfg_path)

    known_flags = {'config', 'dump_config', 'device', 'help'}
    failed = []
    for key, vals in _collect_cli_overrides(argv, known_flags):
        ok, src = deep_get(merged, key)
        src = src if ok else None
        if len(vals) == 1 and vals[0] == '__BOOL_TRUE__':
            conv = True
        else:
            conv = _coerce(src, vals if len(vals) > 1 else vals[0])
        if not set_flat_key(merged, key, conv):
            failed.append(key)

    if failed:
        print('[config] warning: unknown command-line options ignored: %s'
              % ', '.join('--%s' % f for f in failed))

    if args.device is not None:
        merged['device'] = args.device

    cfg = Config(merged)

    if args.dump_config:
        cfg.dump(args.dump_config)
        print('[config] resolved configuration written to: %s' % args.dump_config)

    return cfg


def resolve_device(cfg):
    import torch

    name = getattr(cfg, 'device', None)
    if name:
        if name.startswith('cuda') and not torch.cuda.is_available():
            print('[config] %s requested but CUDA is not available; falling back to cpu' % name)
            return torch.device('cpu')
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
