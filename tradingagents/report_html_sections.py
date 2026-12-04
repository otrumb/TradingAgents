from html import escape

from tradingagents.report_composition import ReportParts


def report_sections(parts: ReportParts) -> tuple[str, str]:
    from tradingagents.report_html import _markdown, _render_agent_text

    md = _markdown()
    contents, body = [], []
    for n, (heading, _folder, written) in enumerate(parts, 1):
        agents = "".join(
            f'<li><a href="#s{n}-{m}"><span class="bar"></span> <span class="label">{escape(agent)}</span></a></li>'
            for m, (agent, _f, _t) in enumerate(written, 1)
        )
        numeral, _, name = heading.partition(". ")
        contents.append(
            f'<li><a href="#s{n}"><span class="num">{escape(numeral)}</span> '
            f'<span class="label">{escape(name)}</span></a><ul>{agents}</ul></li>'
        )
        body.append(f'<section id="s{n}"><h2>{escape(heading)}</h2>')
        for m, (agent, _filename, text) in enumerate(written, 1):
            body.append(f'<h3 id="s{n}-{m}">{escape(agent)}</h3>\n{_render_agent_text(md, text)}')
        body.append("</section>")
    return "".join(contents), "".join(body)
