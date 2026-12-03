use vinculum::System;
fn main() -> Result<(), vinculum::VinculumError> {
    let mut s = System::new();
    s.add_discipline("D1", &[("x", 1), ("y2", 1)], &[("y1", 1)])?;
    s.add_discipline("D2", &[("y1", 1)], &[("y2", 1)])?;
    s.add_discipline("Obj", &[("y1", 1), ("y2", 1)], &[("f", 1)])?;
    s.connect("D1", "y1", "D2", "y1")?;
    s.connect("D2", "y2", "D1", "y2")?;
    s.connect("D1", "y1", "Obj", "y1")?;
    s.connect("D2", "y2", "Obj", "y2")?;
    s.add_design_variable("D1", "x")?;
    s.add_response("Obj", "f")?;
    s.setup()?;
    for (disc, out, input, value) in [
        ("D1", "y1", "x", 1.),
        ("D1", "y1", "y2", 0.5),
        ("D2", "y2", "y1", 0.3),
        ("Obj", "f", "y1", 1.),
        ("Obj", "f", "y2", 1.),
    ] {
        s.set_partial_row_major(disc, out, input, 1, 1, &[value])?;
    }
    println!(
        "adjoint df/dx: {:?}",
        s.compute_totals("Obj", "f", "D1", "x")?.data
    );
    println!(
        "forward df/dx: {:?}",
        s.compute_totals_forward("Obj", "f", "D1", "x")?.data
    );
    Ok(())
}
