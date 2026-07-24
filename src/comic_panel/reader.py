"""Reader HTML template with inline kumiko panel JSON."""

import json


def _page_to_dict(page) -> dict:
    """Convert a PageResult to a kumiko-compatible dict with panels as lists."""
    return {
        "filename": page.filename,
        "size": page.size,
        "panels": [[p.x, p.y, p.w, p.h] for p in page.panels],
        "panel_confidences": [p.conf for p in page.panels],
    }


def render_reader(pages: list, rtl: bool = False) -> str:
    """Render the kumiko-compatible reader HTML page.

    Args:
        pages: List of PageResult objects.
        rtl: If True, enables right-to-left reading mode.

    Returns:
        Complete HTML page string.
    """
    # Serialize pages to kumiko-compatible JSON with panels as [x,y,w,h] arrays
    comics_json = json.dumps(
        [_page_to_dict(p) for p in pages], indent=2
    )

    rtl_option = "numbering: 'rtl'," if rtl else ""

    return f"""<!DOCTYPE html>
<html lang="en" style="height: 100%; margin: 0;">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Suikire</title>
    <link rel="stylesheet" href="/static/style.css">
    <script src="/static/jquery-3.2.1.min.js"></script>
    <script src="/static/reader.js"></script>
    <style>
        *, *::before, *::after {{ box-sizing: border-box; }}
        html, body {{ height: 100%; margin: 0; padding: 0; overflow: hidden; }}
    </style>
    {"<style>[dir='rtl'] .kumiko-reader {{ direction: rtl; }}</style>" if rtl else ""}
</head>
<body>
    <div id="reader" class="kumiko-reader fullpage" style="height: 100%;"{" dir='rtl'" if rtl else ""}></div>
    <script>
    $(document).ready(function() {{
        var _reader = new Reader({{
            container: $('#reader'),
            comicsJson: {comics_json},
            images_dir: '/images/',
            controls: true,
            {rtl_option}
        }});
        _reader.start();

        // Panel stacking: lower-numbered panels on top
        (function() {{
            var observer = new MutationObserver(function() {{
                var panels = $('.panel');
                panels.each(function(i) {{
                    $(this).css('z-index', panels.length - i);
                }});
            }});
            observer.observe($('.kumiko-reader')[0], {{
                childList: true, subtree: true
            }});
        }})();
    }});
    </script>
</body>
</html>"""
