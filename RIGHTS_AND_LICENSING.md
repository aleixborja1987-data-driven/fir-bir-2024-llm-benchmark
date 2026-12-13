# Rights and licensing

This notice covers version 1.0.0 of the FIR/BIR 2024 reproducibility package for JMIR AI manuscript 91300. The grants below apply to the rights held by the contributors in the material supplied with this version.

| Material | Licence | Scope |
| --- | --- | --- |
| Contributor-authored acquisition and analysis software | [MIT](LICENSES/MIT.txt) | The Python code distributed with this release, including the historical acquisition scripts, the reproduction entry point and the answer-extraction, scoring, bootstrap and plotting routines. Retain the copyright and permission notice when redistributing the software. |
| Derived research data and study documentation | [Creative Commons Attribution 4.0 International](LICENSES/CC-BY-4.0.txt) | The researchers’ coded observations and their compilation, summary tables, original figures and accompanying documentation. When sharing or adapting them, credit the creators, link the licence and indicate changes. The licence applies to copyright and applicable database rights held by the contributors. |

Use the author order and title in `CITATION.cff` when citing the package. Identify the version used. Licence texts are included in `LICENSES/`. The licences of external software dependencies continue to apply to those dependencies.

## Ministry examination material

The study used the Spanish Ministry of Health’s FIR and BIR examination materials. This release reports item identifiers, coded observations and derived statistics. The public package omits the question booklets, question stems, option text, figures, original answer-key files and the reference-answer column. Obtain the examination materials through the [Ministry’s Formación Sanitaria Especializada portal](https://fse.sanidad.gob.es/fseweb/#/principal/datosAnteriores/cuadernosExamen). The Ministry’s [legal notice](https://www.sanidad.gob.es/avisoLegal/home.htm) describes its general reuse conditions and third-party rights. The contributors grant no rights in Ministry or other third-party examination material.

## Model providers and acquisition records

The release distributes coded answer choices and outcomes, run identifiers, and numerical measurements such as latency and token counts. Full provider responses, free-text rationales, raw request/response logs and prompts populated with examination content are excluded. This is the depositors’ redaction decision for this release. It does not assert that any provider authorised republication of its raw outputs. Provider and model names identify the systems studied. The research-data licence applies to the contributors’ derived dataset and conveys no rights in third-party content.

The scientific entry point and available files are described in [README.md](README.md). File- and field-level details for the public data are listed in [docs/FIELD_AUDIT.md](docs/FIELD_AUDIT.md).
