| model     | conn_kind   | atlas   | harmonize   | unseen_site   |      kfold |     loso |         drop |
|:----------|:------------|:--------|:------------|:--------------|-----------:|---------:|-------------:|
| logreg    | correlation | cc200   | combat      | passthrough   |   0.652467 | 0.5      |   0.152467   |
| logreg    | correlation | cc200   | none        | passthrough   |   0.647084 | 0.644816 |   0.00226798 |
| rf        | correlation | cc200   | none        | passthrough   |   0.63873  | 0.62949  |   0.0092408  |
| svm       | correlation | cc200   | none        | passthrough   |   0.634998 | 0.614752 |   0.0202459  |
| ridge     | correlation | cc200   | none        | passthrough   |   0.608271 | 0.598141 |   0.0101298  |
| hybrid    | correlation | cc200   | none        | n/a           |   0.593555 | 0.591099 |   0.00245577 |
| gcn       | correlation | cc200   | none        | passthrough   |   0.589256 | 0.596999 |  -0.00774259 |
| gat       | correlation | cc200   | none        | passthrough   |   0.588373 | 0.568139 |   0.0202337  |
| pop_gcn   | correlation | cc200   | none        | passthrough   |   0.518074 | 0.528435 |  -0.0103605  |
| mlp_graph | correlation | cc200   | none        | passthrough   |   0.510079 | 0.514135 |  -0.00405611 |
| logreg    | correlation | cc200   | combat      | reference     | nan        | 0.57922  | nan          |