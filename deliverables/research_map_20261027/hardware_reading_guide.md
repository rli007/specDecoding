# Reading the compiler and hardware from the bottom up

The local implementation is in [/Users/rli7/Desktop/voyager](/Users/rli7/Desktop/voyager). The pinned compiler used by many saved runs is in [scratch/standard_sd_search_20260907/voyager-compiler](../../scratch/standard_sd_search_20260907/voyager-compiler). Keep their provenance separate.

## A concrete reading order

| Step | Read | Question to answer / small artifact to produce |
| --- | --- | --- |
| 1. Top-level interface | [Accelerator.h](/Users/rli7/Desktop/voyager/src/Accelerator.h), [ArchitectureParams.h](/Users/rli7/Desktop/voyager/src/ArchitectureParams.h), [Params.h](/Users/rli7/Desktop/voyager/src/Params.h), [AccelTypes.h](/Users/rli7/Desktop/voyager/src/AccelTypes.h) | Which units exist under each build flag? List command, memory, parameter, start and completion channels; map configured widths to physical widths. |
| 2. Generated mapping | [MapOperation.cc](/Users/rli7/Desktop/voyager/test/toolchain/MapOperation.cc), [MatrixOps.h](/Users/rli7/Desktop/voyager/test/toolchain/MatrixOps.h), [MatrixVectorMultiply.h](/Users/rli7/Desktop/voyager/test/toolchain/MatrixVectorMultiply.h) | For one exported linear operation, derive loop bounds, address strides, padding and engine choice. Draw the input/weight/output layout. |
| 3. Matrix input path | [InputController.h](/Users/rli7/Desktop/voyager/src/InputController.h), [InputScaleController.h](/Users/rli7/Desktop/voyager/src/InputScaleController.h) | How are scratchpad requests generated? What is packed per beat? Which loop changes a request address? What is reused and what blocks when a FIFO is full? |
| 4. Matrix weight path | [WeightController.h](/Users/rli7/Desktop/voyager/src/WeightController.h), [WeightScaleController.h](/Users/rli7/Desktop/voyager/src/WeightScaleController.h), [DoubleBuffer.h](/Users/rli7/Desktop/voyager/src/DoubleBuffer.h) | Follow fetcher→writer→reader→transpose/packer→array. Explain bank toggles, weight_reuse_idx and transpose reuse for one tile. |
| 5. Array pipeline | [MatrixUnit.h](/Users/rli7/Desktop/voyager/src/MatrixUnit.h), [MatrixProcessor.h](/Users/rli7/Desktop/voyager/src/MatrixProcessor.h), [SystolicArray.h](/Users/rli7/Desktop/voyager/src/SystolicArray.h), [ProcessingElement.h](/Users/rli7/Desktop/voyager/src/ProcessingElement.h), [Skewer.h](/Users/rli7/Desktop/voyager/src/Skewer.h) | Draw input/weight/partial-sum directions; count fill, useful, drain and weight-load cycles; check pipeline initiation interval versus observed stalls. |
| 6. Matrix-vector path | [matrix_vector_unit/main.h](/Users/rli7/Desktop/voyager/src/matrix_vector_unit/main.h), [VectorMacUnit.h](/Users/rli7/Desktop/voyager/src/matrix_vector_unit/VectorMacUnit.h) | The source consumes an input vector and weight vector per iteration, unrolls products and tree-reduces them. Where could a loaded weight vector feed several independent inputs? What storage and ports would that require? |
| 7. Vector postprocessing | [VectorPipeline.h](/Users/rli7/Desktop/voyager/src/vector_unit/VectorPipeline.h), [VectorFetch.h](/Users/rli7/Desktop/voyager/src/vector_unit/VectorFetch.h), [OutputController.h](/Users/rli7/Desktop/voyager/src/vector_unit/OutputController.h), [Reducer.h](/Users/rli7/Desktop/voyager/src/vector_unit/Reducer.h), [Accumulator.h](/Users/rli7/Desktop/voyager/src/vector_unit/Accumulator.h) | Separate matrix-vector MAC work from elementwise/reduction work. Identify softmax/norm passes, buffering and dependency stalls. |
| 8. Executable harness | [Harness.cc](/Users/rli7/Desktop/voyager/test/common/Harness.cc), [Simulation.cc](/Users/rli7/Desktop/voyager/test/common/Simulation.cc), [ArrayMemory.cc](/Users/rli7/Desktop/voyager/test/common/ArrayMemory.cc), [TestRunner.cc](/Users/rli7/Desktop/voyager/test/common/TestRunner.cc), [AccuracyTester.cc](/Users/rli7/Desktop/voyager/test/common/AccuracyTester.cc) | Locate initialization, memory behavior, done detection and numerical checks. Establish what timing level a run actually measures. |
| 9. Build and integration | [README](/Users/rli7/Desktop/voyager/README.md), [Makefile](/Users/rli7/Desktop/voyager/Makefile) | Identify the lightweight C++/SystemC path versus synthesis/RTL flows and their tool requirements; record supported invocation before launching anything. |

This is SystemC/C++ HLS, not just a performance-model description. Reading the C++ makes the compiler’s mapping assumptions testable. The README documents commercial Catapult/VCS flows for synthesis/RTL; their availability and licensing should be checked only when those experiments are scheduled.

## What the implementation already shows

The input controller separates fetching, writing and reading. Its fetcher computes a logical address from spatial/channel loop counters, applies layout cases such as head merging or transpose, then calls `send_packed_request` with the dtype, input offset and burst size. The writer places packed responses in a selected local buffer bank; the reader issues local addresses in the compute traversal order. Writer and reader toggle banks at tile boundaries. This separation is what allows a fetch schedule to differ from the array’s consumption order; backpressure and capacity determine whether overlap actually succeeds.

Within a systolic row, each processing element passes the input to its horizontal neighbor. Across rows, weight and partial-sum channels are wired vertically, with the first partial-sum row tied to zero and the last row driving outputs. The vector pipeline has instruction/data stages plus explicit connections to reduction and accumulation modules. It receives matrix or matrix-vector results as well as independently fetched operands. Therefore, a compiler reservation of the vector pipeline can include waiting on a matrix producer; it is not a direct measurement of vector arithmetic occupancy.

[Exact controller, array and vector excerpts](code_and_shapes.md#hardware) accompany these observations. Address units, packing ratios, actual initiation intervals and stalls still need a concrete generated operation and a simulation trace to reconcile with the model.

## Compiler questions to connect to those modules

The [source audit](../../research2/specmquant_20260929/briefing/decisions_hidden_in_code.md) already points to important implementation decisions:

- Single-row linear operations have a matrix-vector/fully-connected classification. Inspect `codegen/node_info.py` and the corresponding dispatch in `codegen/transform/tiling/tiler.py`; do not assume the compiler has no GEMV support.
- The systolic tiler models weight loading as an input-channel partition dimension plus two cycles. A 64-wide partition therefore has a 66-cycle term. This is a model rule to compare against the controller/array schedule, not a measured physical constant.
- Quantizer/lane padding can enlarge work. The saved vector128→256 experiment got slower; inspect `codegen/transform/tiling/padding.py` before interpreting wider lanes as greater useful throughput.
- Norm/softmax costs involve vector passes and setup terms. Inspect `codegen/transform/tiling/cost.py` and the generated operation dimensions.
- A reported vector reservation over a fused matrix/vector operation is not equivalent to the vector datapath executing useful work throughout. Cross-check `codegen/reporting/cost.py` with the actual pipeline.
- Trace timestamps are cycles in these reports. Expand folded records using `operations.json` rather than summing only visible trace spans.

For each anchor kernel, create a one-page reconciliation: logical shape → padded shape → tiling/loop order → addresses/bytes → engine schedule → modeled cycles → simulated cycles. Resolve discrepancies before changing hardware.

## What “multiple-reuse GEMV” should mean

For a weight tile W[O,R] and M ready input rows X[M,R], the useful operation is Y[M,O]=X·Wᵀ. Compare four implementations: M independent GEMV calls; a shared-load multi-vector MAC schedule; a systolic GEMM; and a hybrid dispatch policy. Keep the same precision and outputs.

The existing weight-controller reuse logic is evidence that some reuse exists; it does not prove cross-request or cross-branch reuse on the MVU. A proposed eight-lane engine must identify the common weight register/buffer, broadcast bandwidth, per-lane accumulators, input bandwidth, and arbitration. Measure weight fetches at DRAM **and** scratchpad interfaces. A DRAM reduction can disappear if a baseline already keeps weights resident.

Independent batch requests and same-depth tree siblings can supply ready rows. Future autoregressive tokens within one request generally cannot: the next input depends on the previous output. Carrying all model weights on chip is a capacity assumption, not an automatic consequence of a new loop order.

## SoC and CPU boundary

A native Chipyard/Rocket Scala integration wrapper was not located in the scoped local source inspection. That is a missing integration artifact to locate, not evidence that the accelerator uses RoCC or MMIO.

Use Chipyard’s [RoCC accelerator documentation](https://chipyard.readthedocs.io/en/latest/customization/rocc-accelerators/) and [MMIO peripheral documentation](https://chipyard.readthedocs.io/en/latest/customization/mmio-peripherals/) to understand the alternative integration mechanisms. Then identify the actual wrapper and document: command encoding/registers; address spaces and translation; DMA or coherent access; ownership of scratchpad state; interrupts/polling; synchronization and rollback commands; and measured launch/completion costs.

The CPU need not dominate the architecture study, but short draft/carry kernels can expose command and synchronization latency. Count these costs before declaring idle matrix capacity usable.

