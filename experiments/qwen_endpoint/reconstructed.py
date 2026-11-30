import gzip
import json
import numpy as np

def reconstructed(directory, data, rows):
    """Read independently rebuilt Qwen inputs, keeping frozen data as verification only."""
    if not directory:
        return data, rows, None
    rebuilt = json.loads(gzip.decompress((directory/'Qwen.json.gz').read_bytes()))
    for key in ('ids', 'groups', 'labels', 'folds'):
        assert rebuilt[key] == data[key]
    for key in ('F','D','B'):
        np.testing.assert_allclose(rebuilt[key],data[key],rtol=0,atol=1e-10)
    readings = {r['id']:r for r in json.loads((directory/'Qwen-readings.json').read_bytes())}
    assert set(readings) == {r['case_id'] for r in rows}
    result, words = [], {}
    for row in rows:
        r = readings[row['case_id']]
        token = r['tokens'][-1]
        assert token == row['endpoint_token'] and len(r['tokens']) == 64
        words[str(token)] = r['endpoint_text']
        result.append(dict(row, norm_prompt=r['prompt_norm'], norm_prefix=r['endpoint_norm'], endpoint_token=token))
    return rebuilt, result, words
