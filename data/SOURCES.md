# Fontes

Textos públicos, baixados em 16/12/2026 com `rag download`.

| Arquivo | Norma | Fonte oficial |
| --- | --- | --- |
| `raw/lei-11795-2008.htm` | Lei nº 11.795, de 8 de outubro de 2008 (Lei do Consórcio) | https://www.planalto.gov.br/ccivil_03/_ato2007-2010/2008/lei/l11795.htm |
| `raw/resolucao-bcb-285-2023.json` | Resolução BCB nº 285, de 19 de janeiro de 2023, com a redação da Resolução BCB nº 362/2023 | https://www.bcb.gov.br/estabilidadefinanceira/exibenormativo?tipo=Resolu%C3%A7%C3%A3o%20BCB&numero=285 |

O texto do Planalto marca a redação revogada com `<strike>`; o parser descarta esse texto e os artigos vetados ou revogados. `chunks.jsonl` é gerado por `rag chunks` a partir desses arquivos.

Os textos não substituem os publicados no Diário Oficial da União.
