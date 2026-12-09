"""Make a pdfLaTeX-compatible display variant; original titles remain in evidence."""
from pathlib import Path
O=Path('results/qualitative_catalog_sasrec')
s=(O/'qualitative_catalog_table.tex').read_text()
replacements={r'\jp{空の奇跡}':'Sora no Kiseki',r'\jp{伝説の草原}':'Densetsu no Sougen',r'\jp{でてこいとびきり}Zenkai\jp{パワー}!':'Detekoi Tobikiri Zenkai Power!',r'Invoke -\jp{インヴォーク}-':'Invoke'}
for a,b in replacements.items():s=s.replace(a,b)
assert r'\jp{' not in s
(O/'qualitative_catalog_table_pdflatex.tex').write_text(s)
(O/'preview_pdflatex.tex').write_text(r'''\documentclass[10pt]{article}
\usepackage[a4paper,margin=16mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{booktabs,array}
\pagestyle{empty}
\begin{document}
\input{qualitative_catalog_table_pdflatex.tex}
\end{document}
''')
(O/'title_display_notes.md').write_text('''# Display titles

The main file preserves the Japanese titles. The pdfLaTeX variant uses romanizations and abbreviates Invoke; the exact titles are kept in table_evidence.json.

- Sora no Kiseki: [Rakuten](https://books.rakuten.co.jp/rb/4315393/).
- Densetsu no Sougen (Patrick Stump Remix): [discography](https://japansmusicworld.blogspot.com/2013/02/chemistry.html); Japanese title and remix confirmed by [Sony Music](https://www.sonymusic.co.jp/Music/Info/Chemistry/joint/content.html?fst=0&l=ri&r=19).
- Detekoi Tobikiri Zenkai Power!: [romanization](https://lyricstranslate.com/en/dragon-ball-ost-detekoi-tobikiri-zenkai-p-transliteration).
''')
