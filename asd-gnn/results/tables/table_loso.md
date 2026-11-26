| model     | conn        | atlas   | harmonize   | unseen_site   | bal_acc       | acc           | auc           | sens          | spec          |
|:----------|:------------|:--------|:------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| logreg    | correlation | cc200   | none        | passthrough   | 0.645 ± 0.094 | 0.652 ± 0.093 | 0.693 ± 0.100 | 0.597 ± 0.160 | 0.693 ± 0.139 |
| rf        | correlation | cc200   | none        | passthrough   | 0.629 ± 0.069 | 0.631 ± 0.074 | 0.724 ± 0.084 | 0.480 ± 0.244 | 0.779 ± 0.201 |
| svm       | correlation | cc200   | none        | passthrough   | 0.615 ± 0.089 | 0.622 ± 0.086 | 0.680 ± 0.100 | 0.584 ± 0.147 | 0.645 ± 0.144 |
| ridge     | correlation | cc200   | none        | passthrough   | 0.598 ± 0.096 | 0.600 ± 0.092 | 0.621 ± 0.103 | 0.551 ± 0.122 | 0.645 ± 0.131 |
| gcn       | correlation | cc200   | none        | passthrough   | 0.597 ± 0.089 | 0.580 ± 0.086 | 0.649 ± 0.096 | 0.615 ± 0.283 | 0.579 ± 0.226 |
| hybrid    | correlation | cc200   | none        | n/a           | 0.591 ± 0.085 | 0.591 ± 0.102 | 0.650 ± 0.087 | 0.513 ± 0.200 | 0.669 ± 0.182 |
| logreg    | correlation | cc200   | combat      | reference     | 0.579 ± 0.047 | 0.608 ± 0.062 | 0.686 ± 0.103 | 0.207 ± 0.077 | 0.951 ± 0.045 |
| gat       | correlation | cc200   | none        | passthrough   | 0.568 ± 0.049 | 0.547 ± 0.077 | 0.625 ± 0.097 | 0.714 ± 0.245 | 0.423 ± 0.251 |
| pop_gcn   | correlation | cc200   | none        | passthrough   | 0.541 ± 0.080 | 0.550 ± 0.100 | 0.617 ± 0.145 | 0.389 ± 0.343 | 0.694 ± 0.332 |
| pop_gcn   | correlation | cc200   | none        | passthrough   | 0.516 ± 0.027 | 0.522 ± 0.088 | 0.602 ± 0.118 | 0.204 ± 0.343 | 0.827 ± 0.319 |
| mlp_graph | correlation | cc200   | none        | passthrough   | 0.514 ± 0.058 | 0.547 ± 0.090 | 0.537 ± 0.082 | 0.171 ± 0.263 | 0.857 ± 0.205 |
| logreg    | correlation | cc200   | combat      | passthrough   | 0.500 ± 0.000 | 0.541 ± 0.087 | 0.683 ± 0.096 | 0.000 ± 0.000 | 1.000 ± 0.000 |