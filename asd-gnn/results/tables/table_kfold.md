| model     | conn        | atlas   | harmonize   | unseen_site   | bal_acc       | acc           | auc           | sens          | spec          |
|:----------|:------------|:--------|:------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| logreg    | correlation | cc200   | combat      | passthrough   | 0.652 ± 0.050 | 0.654 ± 0.051 | 0.706 ± 0.050 | 0.631 ± 0.059 | 0.674 ± 0.080 |
| logreg    | correlation | cc200   | none        | passthrough   | 0.647 ± 0.044 | 0.649 ± 0.044 | 0.699 ± 0.045 | 0.616 ± 0.066 | 0.678 ± 0.061 |
| rf        | correlation | cc200   | none        | passthrough   | 0.639 ± 0.052 | 0.648 ± 0.050 | 0.699 ± 0.053 | 0.513 ± 0.086 | 0.764 ± 0.060 |
| svm       | correlation | cc200   | none        | passthrough   | 0.635 ± 0.047 | 0.637 ± 0.046 | 0.686 ± 0.046 | 0.608 ± 0.079 | 0.662 ± 0.060 |
| ridge     | correlation | cc200   | none        | passthrough   | 0.608 ± 0.051 | 0.611 ± 0.051 | 0.651 ± 0.051 | 0.578 ± 0.072 | 0.639 ± 0.080 |
| hybrid    | correlation | cc200   | none        | n/a           | 0.594 ± 0.046 | 0.604 ± 0.040 | 0.629 ± 0.053 | 0.455 ± 0.200 | 0.732 ± 0.146 |
| gcn       | correlation | cc200   | none        | passthrough   | 0.589 ± 0.046 | 0.591 ± 0.047 | 0.647 ± 0.055 | 0.573 ± 0.227 | 0.606 ± 0.217 |
| gat       | correlation | cc200   | none        | passthrough   | 0.588 ± 0.040 | 0.589 ± 0.041 | 0.636 ± 0.057 | 0.580 ± 0.231 | 0.597 ± 0.219 |
| pop_gcn   | correlation | cc200   | none        | passthrough   | 0.518 ± 0.034 | 0.546 ± 0.029 | 0.608 ± 0.047 | 0.151 ± 0.232 | 0.886 ± 0.195 |
| mlp_graph | correlation | cc200   | none        | passthrough   | 0.510 ± 0.033 | 0.506 ± 0.048 | 0.534 ± 0.075 | 0.564 ± 0.426 | 0.456 ± 0.431 |