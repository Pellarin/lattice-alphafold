# Copy the exported files from work/web into ../docs, the folder GitHub Pages serves.
# Weights are stored as base64 inside JSON (<name>.weights.json), which the page decodes into a Float32Array.
import base64, json, os, shutil

here = os.path.dirname(os.path.abspath(__file__))
web = os.path.join(os.environ.get('AFDIR', os.path.join(here, 'work')), 'web')
docs = os.path.join(here, '..', 'docs')

for name in ['msa_pae', 'single_pae']:
    raw = open(os.path.join(web, name + '.bin'), 'rb').read()
    json.dump({'dtype': 'float32', 'b64': base64.b64encode(raw).decode()}, open(os.path.join(docs, name + '.weights.json'), 'w'))
for f in ['msa_pae.json', 'single_pae.json', 'db.json', 'summary.json']:
    shutil.copy(os.path.join(web, f), os.path.join(docs, f))
print('docs/ updated')
