"""web/droidscope_template.html에 derived/web_data.json을 넣어 web/droidscope.html을 만든다.

derived/embedding.json(code/make_embedding.py)이 있으면 '시연 지도' 데이터로 함께 넣는다.

사용: python web/build_web.py                 (브라우저로 바로 여는 파일)
      python web/build_web.py --artifact      (claude.ai artifact로 올릴 본문만)
"""
import argparse
from pathlib import Path

here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(here.parent / "derived" / "web_data.json"))
ap.add_argument("--emb", default=str(here.parent / "derived" / "embedding.json"), help="있으면 '시연 지도' 데이터로 넣음")
ap.add_argument("--out", default=str(here / "droidscope.html"))
ap.add_argument("--artifact", action="store_true", help="<!doctype>·<html>·<body> 없이 본문만 쓴다")
a = ap.parse_args()
data = Path(a.data).read_text(encoding="utf-8").rstrip()
emb = Path(a.emb)
if emb.exists():
    assert data.endswith("}") and '"emb":' not in data[-200:]
    data = data[:-1] + ',"emb":' + emb.read_text(encoding="utf-8").strip() + "}"
    print(f"시연 지도 데이터 포함: {emb}")
else:
    print(f"[주의] {emb}가 없어 '시연 지도'는 빈 칸으로 나와요 (code/make_embedding.py를 먼저 실행).")
tpl = (here / "droidscope_template.html").read_text(encoding="utf-8")
assert tpl.count("__DATA__") == 1
body = tpl.replace("__DATA__", data.replace("</", "<\\/"))
if not a.artifact:
    body = ('<!doctype html>\n<html lang="ko"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
            '<style>body{margin:0}[hidden]{display:none!important}</style></head><body>\n' + body + '\n</body></html>\n')
out = Path(a.out)
out.write_text(body, encoding="utf-8")
print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
