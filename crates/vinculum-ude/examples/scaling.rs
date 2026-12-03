//! Run with `cargo run --release -p vinculum-ude --example scaling -- --help`.
#![forbid(unsafe_code)]

#[path = "../tests/support/mod.rs"]
mod support;

use std::{
    error::Error,
    fs::File,
    hint::black_box,
    io::{self, BufWriter, Write},
    path::PathBuf,
    time::{Duration, Instant},
};
use support::large_coupling::Coupling;
use support::scalable::{approaches, build, check, Config, Pattern, Topology};
use vinculum_ude::{Backend, Coloring, Direction, Options};

const HELP: &str = "Scalable Rust graph/UDE benchmark (release mode recommended)

USAGE:
  cargo run --release --locked -p vinculum-ude --example scaling -- [OPTIONS]

OPTIONS (comma-separated lists produce a Cartesian product):
  --disciplines LIST       Computational discipline counts [8,32]
  --inputs LIST            Scalar forward input ports per discipline [4,8]
  --outputs LIST           Scalar output ports per discipline [4,8]
  --coupling-width LIST    Independent coupling-state widths [scalar-port mode]
  --coupling-block N       Dense mixing block size in coupling mode [128]
  --topologies LIST        chain,pairs,tail-cycle,ring [chain,pairs]; ring needs coupling mode
  --patterns LIST          separable,dense [separable,dense]
  --methods LIST           graph,graph-colored,dense-naive,sparse-naive,sparse-reuse,
                          sparse-batch,sparse-colored,sparse-auto,dense-batch-auto
                          [all methods]
  --scopes LIST            cold-query,refactor-query,cached-query,workspace
                          [all scopes]
  --threads N              Threads for both methods; 0 = all cores [1]
  --graph-directions LIST  forward,reverse,auto [forward,reverse]
  --samples N              Timed sample batches per entry [15]
  --sample-ms N            Target milliseconds per sample batch [10]
  --dense-max-states N     Skip dense methods above this global size [512]
                          Use 0 to remove the limit.
  --csv PATH              Write CSV to a file [stdout]
  --help                  Print this help

Two extra disciplines unpack the design vector and pack the response vector.
Pairs require an even discipline count; their first member has an additional
feedback input port per forward input. Different widths use modulo channel
routing. Every timed method is checked against independent pair elimination.
Cold queries include structural analysis (coloring, symbolic LU, assembly
maps) and numeric assembly/factorization. Refactor queries reuse structural
analysis and rebuild only numeric factors, as at a new operating point with
unchanged sparsity. Cached queries exclude preparation but allocate totals. UDE workspace excludes buffer allocation too.
Setup, partial insertion, and reference calculation are never timed.
In coupling mode, inputs/outputs are design/response seed counts; each
discipline has coupling-width state components. Blocks mix densely, with
independent analytic projector references. Use --patterns dense for heavy LU.
Cold graph coloring is rebuilt per invocation, as it is for the UDE.
";

struct Arguments {
    disciplines: Vec<usize>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    topologies: Vec<Topology>,
    patterns: Vec<Pattern>,
    methods: Vec<String>,
    scopes: Vec<String>,
    samples: usize,
    sample_time: Duration,
    dense_max_states: usize,
    csv: Option<PathBuf>,
    coupling_width: Vec<usize>,
    coupling_block: usize,
    graph_directions: Vec<Direction>,
    threads: usize,
}

impl Arguments {
    fn parse() -> Result<Option<Self>, Box<dyn Error>> {
        let mut result = Self {
            disciplines: vec![8, 32],
            inputs: vec![4, 8],
            outputs: vec![4, 8],
            topologies: vec![Topology::Chain, Topology::Pairs],
            patterns: vec![Pattern::Separable, Pattern::Dense],
            methods: ["graph", "graph-colored"]
                .into_iter()
                .chain(approaches().iter().map(|(name, _)| *name))
                .map(str::to_owned)
                .collect(),
            scopes: ["cold-query", "refactor-query", "cached-query", "workspace"]
                .map(str::to_owned)
                .to_vec(),
            samples: 15,
            sample_time: Duration::from_millis(10),
            dense_max_states: 512,
            csv: None,
            coupling_width: vec![0],
            coupling_block: 128,
            graph_directions: vec![Direction::Forward, Direction::Reverse],
            threads: 1,
        };
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                print!("{HELP}");
                return Ok(None);
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            match flag.as_str() {
                "--disciplines" => result.disciplines = numbers(&value)?,
                "--inputs" => result.inputs = numbers(&value)?,
                "--outputs" => result.outputs = numbers(&value)?,
                "--coupling-width" => result.coupling_width = numbers(&value)?,
                "--coupling-block" => result.coupling_block = value.parse()?,
                "--graph-directions" => {
                    result.graph_directions = value
                        .split(',')
                        .map(|v| match v {
                            "forward" => Ok(Direction::Forward),
                            "reverse" => Ok(Direction::Reverse),
                            "auto" => Ok(Direction::Auto),
                            _ => Err(format!("unknown direction: {v}")),
                        })
                        .collect::<Result<_, _>>()?
                }
                "--topologies" => {
                    result.topologies = value
                        .split(',')
                        .map(|v| match v {
                            "chain" => Ok(Topology::Chain),
                            "pairs" => Ok(Topology::Pairs),
                            "tail-cycle" => Ok(Topology::TailCycle),
                            "ring" => Ok(Topology::Ring),
                            _ => Err(format!("unknown topology: {v}")),
                        })
                        .collect::<Result<_, _>>()?
                }
                "--patterns" => {
                    result.patterns = value
                        .split(',')
                        .map(|v| match v {
                            "separable" => Ok(Pattern::Separable),
                            "dense" => Ok(Pattern::Dense),
                            _ => Err(format!("unknown pattern: {v}")),
                        })
                        .collect::<Result<_, _>>()?
                }
                "--methods" => result.methods = names(&value, &result.methods)?,
                "--scopes" => {
                    result.scopes = names(
                        &value,
                        &[
                            "cold-query".into(),
                            "refactor-query".into(),
                            "cached-query".into(),
                            "workspace".into(),
                        ],
                    )?
                }
                "--samples" => result.samples = value.parse()?,
                "--sample-ms" => result.sample_time = Duration::from_millis(value.parse()?),
                "--dense-max-states" => result.dense_max_states = value.parse()?,
                "--csv" => result.csv = Some(value.into()),
                "--threads" => result.threads = value.parse()?,
                _ => return Err(format!("unknown option: {flag}").into()),
            }
        }
        if result.samples == 0 || result.sample_time.is_zero() {
            return Err("samples and sample-ms must be positive".into());
        }
        // Validate the complete sweep before starting any expensive work.
        for config in result.configs() {
            config.validate()?;
        }
        Ok(Some(result))
    }
    fn configs(&self) -> Vec<Config> {
        let mut configs = Vec::new();
        for &disciplines in &self.disciplines {
            for &inputs in &self.inputs {
                for &outputs in &self.outputs {
                    for &topology in &self.topologies {
                        for &pattern in &self.patterns {
                            for &width in &self.coupling_width {
                                configs.push(Config {
                                    disciplines,
                                    inputs,
                                    outputs,
                                    topology,
                                    pattern,
                                    coupling: (width > 0).then_some(Coupling {
                                        width,
                                        block_size: self.coupling_block,
                                    }),
                                });
                            }
                        }
                    }
                }
            }
        }
        configs
    }
    fn scope(&self, name: &str) -> bool {
        self.scopes.iter().any(|s| s == name)
    }
    fn method(&self, name: &str) -> bool {
        self.methods.iter().any(|s| s == name)
    }
}

fn numbers(value: &str) -> Result<Vec<usize>, Box<dyn Error>> {
    let mut values = value
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()?;
    values.sort_unstable();
    values.dedup();
    Ok(values)
}
fn names(value: &str, valid: &[String]) -> Result<Vec<String>, Box<dyn Error>> {
    value
        .split(',')
        .map(|v| {
            if valid.iter().any(|s| s == v) {
                Ok(v.to_owned())
            } else {
                Err(format!("unknown selection: {v}").into())
            }
        })
        .collect()
}

struct Timing {
    median_ns: f64,
    p10_ns: f64,
    p90_ns: f64,
    iterations: u64,
}

/// Calibrate a batch long enough to amortize the timer, then measure repeated
/// batches. Quantiles describe observed batch means, not confidence intervals.
fn measure(args: &Arguments, mut run: impl FnMut()) -> Timing {
    for _ in 0..2 {
        run();
    }
    let mut iterations = 1_u64;
    loop {
        let start = Instant::now();
        for _ in 0..iterations {
            run();
        }
        let elapsed = start.elapsed();
        if elapsed >= args.sample_time / 4 || iterations >= 1_000_000 {
            let ratio = args.sample_time.as_secs_f64() / elapsed.as_secs_f64().max(1e-9);
            iterations = ((iterations as f64 * ratio).ceil() as u64).clamp(1, 1_000_000);
            break;
        }
        iterations *= 2;
    }
    let mut samples = Vec::with_capacity(args.samples);
    for _ in 0..args.samples {
        let start = Instant::now();
        for _ in 0..iterations {
            run();
        }
        samples.push(start.elapsed().as_secs_f64() * 1e9 / iterations as f64);
    }
    samples.sort_by(f64::total_cmp);
    let quantile = |fraction: f64| {
        let index = fraction * (samples.len() - 1) as f64;
        let low = index.floor() as usize;
        let high = index.ceil() as usize;
        samples[low] + (samples[high] - samples[low]) * (index - low as f64)
    };
    Timing {
        median_ns: quantile(0.5),
        p10_ns: quantile(0.1),
        p90_ns: quantile(0.9),
        iterations,
    }
}

/// Operation counts shared by graph and UDE rows.
struct Counts {
    direction: Direction,
    seed_count: usize,
    linear_solve_calls: usize,
    factorizations: usize,
}
impl From<&vinculum_ude::Stats> for Counts {
    fn from(s: &vinculum_ude::Stats) -> Self {
        Self {
            direction: s.direction,
            seed_count: s.seed_count,
            linear_solve_calls: s.linear_solve_calls,
            factorizations: s.factorizations,
        }
    }
}
impl From<&vinculum::Stats> for Counts {
    fn from(s: &vinculum::Stats) -> Self {
        Self {
            direction: s.direction,
            seed_count: s.seed_count,
            linear_solve_calls: s.linear_solve_calls,
            factorizations: s.factorizations,
        }
    }
}

struct Row<'a> {
    config: Config,
    states: usize,
    state_entries: usize,
    method: &'a str,
    scope: &'a str,
    options: Option<Options>,
    stats: Counts,
    error: f64,
    graph_coloring: Coloring,
    coloring_preparations: usize,
}

fn record(
    out: &mut impl Write,
    args: &Arguments,
    row: Row<'_>,
    run: impl FnMut(),
) -> io::Result<()> {
    if row.config.coupling.is_some() {
        eprintln!(
            "  {} / {}: {} seeds, {} LU builds",
            row.method, row.scope, row.stats.seed_count, row.stats.factorizations
        );
    }
    let timing = measure(args, run);
    let config = row.config;
    let (backend, coloring, reuse, batch) = row
        .options
        .map(|o| {
            (
                format!("{:?}", o.backend),
                format!("{:?}", o.coloring),
                o.reuse_factorization.to_string(),
                o.batch_rhs.to_string(),
            )
        })
        .unwrap_or_else(|| {
            (
                "local-auto".into(),
                format!("{:?}", row.graph_coloring),
                (row.scope != "cold-query").to_string(),
                "true".into(),
            )
        });
    writeln!(
        out,
        "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:?},{},{},{},{:.9e},{:.3},{:.3},{:.3},{},{},{},{},{},{},{},{},{},{}",
        config.disciplines,
        config.disciplines + 2,
        config.inputs,
        config.outputs,
        config.topology.name(),
        config.pattern.name(),
        row.states,
        row.state_entries,
        row.method,
        row.scope,
        backend,
        coloring,
        reuse,
        batch,
        row.stats.direction,
        row.stats.seed_count,
        row.stats.linear_solve_calls,
        row.stats.factorizations,
        row.error,
        timing.median_ns,
        timing.p10_ns,
        timing.p90_ns,
        timing.iterations,
        args.samples,
        args.sample_time.as_millis(),
        config.coupling.map_or(0, |c| c.width),
        config.coupling.map_or(0, |c| c.block_size),
        config.disciplines * config.coupling.map_or(config.outputs, |c| c.width),
        match config.topology { Topology::Chain => 0, Topology::Pairs => config.disciplines / 2, Topology::TailCycle | Topology::Ring => 1 },
        match config.topology { Topology::Chain => 0, Topology::Pairs | Topology::TailCycle => 2 * config.coupling.map_or(config.outputs, |c| c.width), Topology::Ring => config.disciplines * config.coupling.unwrap().width },
        row.coloring_preparations,
        args.threads,
    )?;
    out.flush()
}

fn main() -> Result<(), Box<dyn Error>> {
    let Some(args) = Arguments::parse()? else {
        return Ok(());
    };
    if cfg!(debug_assertions) {
        eprintln!("Warning: debug build; use --release for meaningful timings.");
    }
    let writer: Box<dyn Write> = match &args.csv {
        Some(path) => Box::new(File::create(path)?),
        None => Box::new(io::stdout()),
    };
    let mut out = BufWriter::new(writer);
    writeln!(out, "disciplines,total_disciplines,inputs,outputs,topology,pattern,states,state_entries,method,scope,backend,coloring,reuse_factorization,batch_rhs,direction,seeds,solve_calls,factorizations,max_abs_error,median_ns,p10_ns,p90_ns,iterations_per_sample,samples,target_sample_ms,coupling_width,coupling_block,coupling_variables,scc_count,largest_scc,coloring_preparations,threads")?;
    let configs = args.configs();
    for (index, config) in configs.iter().copied().enumerate() {
        eprintln!("[{}/{}] {:?}", index + 1, configs.len(), config);
        let (fixture, reference) = build(config);
        let lin = fixture.linearization();
        let states = lin.state_storage().nrows();
        let state_entries = lin.state_storage().stored_entries();
        for (family, coloring) in [
            ("graph", Coloring::None),
            ("graph-colored", Coloring::Greedy),
        ] {
            if !args.method(family) {
                continue;
            }
            for &direction in &args.graph_directions {
                let method = format!(
                    "{family}-{}",
                    match direction {
                        Direction::Forward => "forward",
                        Direction::Reverse => "reverse",
                        Direction::Auto => "auto",
                    }
                );
                let graph_options = vinculum::Options {
                    direction,
                    coloring,
                    threads: args.threads,
                    ..Default::default()
                };
                for scope in ["cold-query", "refactor-query", "cached-query"] {
                    if !args.scope(scope) {
                        continue;
                    }
                    fixture.graph.clear_factorizations();
                    let query = |fixture: &support::Fixture| {
                        fixture
                            .graph
                            .compute_totals_with_options(
                                &fixture.response.0,
                                &fixture.response.1,
                                &fixture.design.0,
                                &fixture.design.1,
                                graph_options,
                            )
                            .unwrap()
                    };
                    check(&query(&fixture).totals.data, &reference);
                    let reset = |fixture: &support::Fixture| match scope {
                        "cold-query" => {
                            fixture.graph.clear_symbolic_analyses();
                            fixture.graph.clear_coloring_plans();
                        }
                        "refactor-query" => fixture.graph.clear_factorizations(),
                        _ => {}
                    };
                    reset(&fixture);
                    let result = query(&fixture);
                    let error = check(&result.totals.data, &reference);
                    let coloring_preparations = result.stats.coloring_preparations;
                    let stats = Counts::from(&result.stats);
                    record(
                        &mut out,
                        &args,
                        Row {
                            config,
                            states,
                            state_entries,
                            method: &method,
                            scope,
                            options: None,
                            stats,
                            error,
                            graph_coloring: coloring,
                            coloring_preparations,
                        },
                        || {
                            reset(&fixture);
                            black_box(query(&fixture));
                        },
                    )?;
                }
            }
        }
        for (method, options) in approaches() {
            if !args.method(method) {
                continue;
            }
            if options.backend == Backend::DenseLu
                && args.dense_max_states > 0
                && states > args.dense_max_states
            {
                eprintln!(
                    "  skip {method}: {states} states > dense limit {}",
                    args.dense_max_states
                );
                continue;
            }
            let options = Options {
                threads: args.threads,
                ..options
            };
            if args.scope("cold-query") {
                let result = fixture.ude_totals(options);
                let error = check(result.totals.as_slice(), &reference);
                record(
                    &mut out,
                    &args,
                    Row {
                        config,
                        states,
                        state_entries,
                        method,
                        scope: "cold-query",
                        options: Some(options),
                        stats: Counts::from(&result.stats),
                        error,
                        graph_coloring: Coloring::None,
                        coloring_preparations: usize::from(options.coloring == Coloring::Greedy),
                    },
                    || {
                        black_box(fixture.ude_totals(options));
                    },
                )?;
            }
            if args.scope("refactor-query") {
                // Structure is analyzed once; each query reassembles values,
                // refactors numerically, and solves.
                let analysis = lin.analyze(options)?;
                let refreshed = fixture.linearization();
                let prepared = refreshed.prepare_with(&analysis)?;
                let mut result = prepared.solve()?;
                result.stats.factorizations += prepared.preparation_factorizations();
                let error = check(result.totals.as_slice(), &reference);
                let stats = Counts::from(&result.stats);
                record(
                    &mut out,
                    &args,
                    Row {
                        config,
                        states,
                        state_entries,
                        method,
                        scope: "refactor-query",
                        options: Some(options),
                        stats,
                        error,
                        graph_coloring: Coloring::None,
                        coloring_preparations: 0,
                    },
                    || {
                        let lin = fixture.linearization();
                        black_box(lin.prepare_with(&analysis).unwrap().solve().unwrap());
                    },
                )?;
            }
            if args.scope("cached-query") || args.scope("workspace") {
                let prepared = lin.prepare(options)?;
                if args.scope("cached-query") {
                    let result = prepared.solve()?;
                    let error = check(result.totals.as_slice(), &reference);
                    record(
                        &mut out,
                        &args,
                        Row {
                            config,
                            states,
                            state_entries,
                            method,
                            scope: "cached-query",
                            options: Some(options),
                            stats: Counts::from(&result.stats),
                            error,
                            graph_coloring: Coloring::None,
                            coloring_preparations: 0,
                        },
                        || {
                            black_box(prepared.solve().unwrap());
                        },
                    )?;
                }
                if args.scope("workspace") {
                    let mut workspace = prepared.workspace();
                    let stats = prepared.solve_into(&mut workspace)?;
                    let error = check(workspace.totals.as_slice(), &reference);
                    record(
                        &mut out,
                        &args,
                        Row {
                            config,
                            states,
                            state_entries,
                            method,
                            scope: "workspace",
                            options: Some(options),
                            stats: Counts::from(&stats),
                            error,
                            graph_coloring: Coloring::None,
                            coloring_preparations: 0,
                        },
                        || {
                            black_box(prepared.solve_into(&mut workspace).unwrap());
                            black_box(&workspace.totals);
                        },
                    )?;
                }
            }
        }
    }
    eprintln!("Complete: all timed configurations passed derivative checks.");
    Ok(())
}
