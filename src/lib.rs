use pyo3::prelude::*;

mod scheduler;
mod executor;
mod storage;
mod inference;
mod backend;
mod gpu;
mod memory_manager;
mod streaming;

use scheduler::Scheduler;
use executor::Executor;
use storage::Storage;
use inference::{InferenceOptimizer, ModelOptimizationPlan};
use gpu::{GPUInfo, CUDAProfiler};
use memory_manager::MemoryPool;

fn not_implemented(method: &str) -> PyErr {
    pyo3::exceptions::PyNotImplementedError::new_err(format!(
        "_core.Platform.{method}() is not implemented; use pystreamai.Platform instead"
    ))
}

#[pyclass]
pub struct Platform {
    scheduler: Scheduler,
    executor: Executor,
    storage: Storage,
    inference_optimizer: InferenceOptimizer,
}

#[pymethods]
impl Platform {
    #[new]
    fn new() -> Self {
        Platform {
            scheduler: Scheduler::new(),
            executor: Executor::new(),
            storage: Storage::new(),
            inference_optimizer: InferenceOptimizer::new(),
        }
    }

    fn optimize_inference(&self, model_id: String) -> PyResult<String> {
        let plan = ModelOptimizationPlan::for_model(model_id);
        Ok(format!(
            "Optimization: {} | Expected speedup: {:.1}x",
            plan.estimated_latency_reduction(),
            plan.expected_speedup()
        ))
    }

    fn train(&self, _model_id: String, _dataset: String) -> PyResult<String> {
        Err(not_implemented("train"))
    }

    fn serve(&self, _model_id: String, _replicas: usize) -> PyResult<String> {
        Err(not_implemented("serve"))
    }

    fn predict(&self, _model_id: String, _data: String) -> PyResult<String> {
        Err(not_implemented("predict"))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Platform>()?;
    m.add_class::<GPUInfo>()?;
    m.add_class::<CUDAProfiler>()?;
    m.add_class::<MemoryPool>()?;
    Ok(())
}
