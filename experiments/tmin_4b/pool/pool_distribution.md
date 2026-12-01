# Our pool's composition vs. the full TMax v1.1 corpus

Pool: `tmax_v11_4b_pool_combined.json` (2026-11-04T20:22:23+00:00).
Balance = exp(H) / N (TMax paper, Eq. 1). TVD = total-variation distance.

### domain (9 buckets)

| | TMax v1.1, all 13,565 | our pool (796) |
|---|---|---|
| data_querying | 12.1% | 11.2% |
| data_science | 12.0% | 14.3% |
| software_engineering | 11.8% | 7.3% |
| scientific_computing | 11.7% | 12.4% |
| file_operations | 11.4% | 11.9% |
| data_processing | 11.0% | 14.2% |
| debugging | 10.1% | 10.6% |
| system_administration | 10.1% | 8.7% |
| security | 9.8% | 9.4% |
| **balance** | 0.997 (paper: 0.997) | 0.979 |
| **TVD** | | 0.072 |

### task_complexity (4 buckets)

| | TMax v1.1, all 13,565 | our pool (796) |
|---|---|---|
| short | 25.5% | 30.8% |
| complex | 25.4% | 27.3% |
| moderate | 24.7% | 27.8% |
| intricate | 24.4% | 14.2% |
| **balance** | 1.000 | 0.964 |
| **TVD** | | 0.102 |

### command_complexity (3 buckets)

| | TMax v1.1, all 13,565 | our pool (796) |
|---|---|---|
| bash-only | 34.0% | 37.6% |
| bash and code | 33.1% | 33.8% |
| bash, code, and system services | 32.9% | 28.6% |
| **balance** | 1.000 | 0.994 |
| **TVD** | | 0.042 |

### skill_type (29 buckets)

| | TMax v1.1, all 13,565 | our pool (796) |
|---|---|---|
| Systems | 11.4% | 11.8% |
| Algorithmic | 10.9% | 10.9% |
| Mathematical | 9.4% | 9.0% |
| Data Processing | 9.2% | 10.4% |
| Testing | 9.1% | 9.4% |
| Web Security | 3.6% | 1.6% |
| Data Comprehension | 3.1% | 2.6% |
| Result Processing | 3.1% | 3.3% |
| Graph Processing | 3.0% | 2.4% |
| Query Construction | 2.9% | 2.9% |
| File I/O | 2.4% | 3.1% |
| Data Parsing | 2.4% | 2.8% |
| Archives | 2.3% | 2.6% |
| Navigation | 2.2% | 1.9% |
| Transformation | 2.1% | 1.5% |
| Statistical | 2.0% | 2.4% |
| Process/Service | 1.8% | 1.4% |
| Filesystem | 1.8% | 1.5% |
| Shell Scripting | 1.7% | 1.1% |
| Configuration | 1.7% | 1.6% |
| Multi-Language | 1.7% | 1.3% |
| Data I/O | 1.6% | 2.9% |
| String/Text | 1.6% | 1.8% |
| Deployment | 1.6% | 1.6% |
| Time Series | 1.6% | 1.8% |
| Manipulation | 1.5% | 2.3% |
| Network | 1.5% | 1.4% |
| Forensics | 1.4% | 1.6% |
| Debugging | 1.4% | 1.0% |
| **balance** | 0.738 (paper: 0.738) | 0.716 |
| **TVD** | | 0.067 |

### language (8 buckets)

| | TMax v1.1, all 13,565 | our pool (796) |
|---|---|---|
| Python | 35.5% | 34.4% |
| Bash | 15.2% | 20.2% |
| C | 14.2% | 8.7% |
| C++ | 10.2% | 11.6% |
| Go | 7.2% | 6.2% |
| Rust | 7.1% | 7.4% |
| multi-language | 5.7% | 6.2% |
| any (model's choice) | 4.8% | 5.4% |
| **balance** | 0.797 | 0.791 |
| **TVD** | | 0.077 |

