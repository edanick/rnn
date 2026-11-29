# Recurrent Neural Networks (RNN)

The recurrent-network bundle of the Silver numerical stack. It owns the
representation of a sequence, the three families of recurrent cell, the layer
that runs a cell over a sequence, the layer that runs a cell in both
directions, and the stack of layers that reads a sequence with more than one
layer.

Everything here is plain Silver over `float64`. The bundle depends on the
dense numeric core (`ndarray`) and on nothing else.

## Ownership and layering

- **Layer:** neural-network libraries (layer 4 of the architecture in
  `artificial/NOTE.md`). It composes the numeric core of layer 2 and the
  reusable components it owns itself.
- **Depends on:** the numeric core bundle (`ndarray`) for its dense matrix,
  the matrix product, the matrix–vector product, the two scalar nonlinearities
  the cells need and the seeded random source, and the Silver standard
  library's `math` module.
- **Owns:** the sequence and the answer of a sequence; the plain, the memory
  and the update cell; the recurrent layer; the bidirectional layer; the
  stack of recurrent layers.
- **Must not duplicate:** matrix storage, matrix multiplication, matrix–vector
  products, the logistic curve, the hyperbolic tangent, the reductions or the
  random source. Those come from the numeric core and are called here
  unchanged.
- **Must not contain:** training. There is no differentiation, no optimizer,
  no loss and no training loop. The parameters are held as fields and set by
  the caller, or drawn from a caller-supplied random source with a
  caller-supplied spread.
- **Must not contain:** the removal of components between the layers of a
  stack. That is a layer-3 capability, and this bundle is inference only.
- **No GPU path.** GPU execution is a separate design obligation in
  `NOTE.md`; the device kernels that an application uses today live in that
  application, not in this bundle.

### Where the shared components belong

The dense matrix, the matrix product, the logistic curve and the hyperbolic
tangent are layer-2 capabilities, and this bundle imports them from the
numeric core. The removal of components and the rule that draws the weights
of a transform are layer-3 capabilities: they live in the perceptron bundle
today, because no layer-3 bundle exists yet. This bundle therefore takes its
parameters from the caller, and it offers a seeded factory that draws them
from the caller's random source with the caller's spread.

The cell families are this bundle's own reusable components: the recurrent
layer, the bidirectional layer and the stack all run one of them, and a
network family that needs a recurrent cell imports it from here.

## Modules

| Module | Source file | Responsibility |
| --- | --- | --- |
| `sequence` | `src/sequence.sr` | The sequence: the steps of a batch of feature vectors, the real length of every item, the answer of a sequence and the factory for a sequence whose items all have every step. |
| `state` | `src/state.sr` | The state a layer carries from one step to the next: the answer of the layer and the memory of the cell. |
| `cell` | `src/cell.sr` | The families of recurrent cell and the number of gates every family computes. |
| `plain_cell` | `src/plain_cell.sr` | The plain cell: the new answer from the step and the answer of the step before. |
| `memory_cell` | `src/memory_cell.sr` | The memory cell: the input, forget, candidate and output gates and the memory the cell keeps. |
| `update_cell` | `src/update_cell.sr` | The update cell: the reset gate, the update gate and the candidate, and the two places the reset gate may take. |
| `recurrent_layer` | `src/recurrent_layer.sr` | The layer that runs a cell over the steps of a sequence, and the seeded factory that draws its parameters. |
| `bidirectional_layer` | `src/bidirectional_layer.sr` | The layer that runs a cell in both directions and joins the two answers. |
| `stacked_layer` | `src/stacked_layer.sr` | The stack of layers that reads a sequence with more than one layer. |

The module names match their file names.

## Public API

### `sequence`

A sequence is a batch of sequences of feature vectors. One step of a sequence
is a matrix: a row is one item of the batch and a column is one feature
channel. Every step of a sequence has the same shape.

The items of a batch may be shorter than one another. The length of every
item is held beside the steps, and the steps beyond the length of an item are
padding. A layer leaves the state of a padded item alone. In the forward
direction the item therefore repeats the last answer it was given; in the
backward direction the padded steps are read first, and the item holds the
state that direction started with until it reaches the steps it takes part
in.

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `Sequence` | `construct(Matrix[] steps, int[] lengths)` | A sequence with the given steps and the given number of real steps for every item of the batch. The two lists must agree: a list of lengths that does not have one entry for every item of the batch is refused with `LengthException`, a length outside the number of steps with `ArgumentException`, and a step whose shape differs from the shape of the first step with `ArgumentException`. The list of steps is copied, so a later change to the caller's array does not change the sequence; the matrices themselves are shared with the caller. |
| `uniformSequence` | `Sequence uniformSequence(Matrix[] steps)` | A sequence whose every item has every step. The lengths are built for the caller. |
| `Sequence.stepCount` | `int stepCount()` | The number of steps. |
| `Sequence.batchCount` | `int batchCount()` | The number of items in the batch. |
| `Sequence.channels` | `int channels()` | The number of feature channels of every step. |
| `Sequence.stepAt` | `Matrix stepAt(int index)` | One step of the sequence. |
| `Sequence.lengthAt` | `int lengthAt(int item)` | The number of real steps of one item of the batch. The steps beyond it are padding. |
| `Sequence.lengths` | `int[] lengths()` | The number of real steps of every item of the batch. |
| `Sequence.hasUniformLength` | `bool hasUniformLength()` | Whether every item of the batch has all of the steps. |
| `Sequence.isActiveAt` | `bool isActiveAt(int item, int step)` | Whether the item of the batch takes part in the step. An item takes part in the steps before the end of its own length. |
| `SequenceResult` | `construct(Matrix[] outputs, RecurrentState[] finalStates)` | The answer of a layer that ran over a sequence: one matrix per step, and the state every layer that ran reached at the end of the sequence. |
| `SequenceResult.stepCount` | `int stepCount()` | The number of steps of the answer. |
| `SequenceResult.batchCount` | `int batchCount()` | The number of items of the answer. |
| `SequenceResult.channels` | `int channels()` | The number of channels of every step of the answer. |
| `SequenceResult.outputAt` | `Matrix outputAt(int step)` | The answer of one step. |
| `SequenceResult.outputs` | `Matrix[] outputs()` | The answer of every step. |
| `SequenceResult.finalStates` | `RecurrentState[] finalStates()` | The state every layer that ran reached at the end of the sequence. One entry for a layer, two for a bidirectional layer, and one for every layer of a stack. |
| `SequenceResult.finalState` | `RecurrentState finalState()` | The state of the first layer that ran. |

### `state`

The state a layer carries from one step to the next. The answer of the layer
is the hidden state: one row for every item of the batch and one column for
every hidden channel. A cell that keeps a memory of its own carries that
memory beside the answer.

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `RecurrentState` | `construct(Matrix hidden, Matrix carry)` | The answer of the layer and the memory of the cell. A cell that keeps no memory passes nothing for the memory. A missing answer is refused with `ArgumentException`. |
| `RecurrentState.hidden` | `Matrix hidden()` | The answer of the layer. |
| `RecurrentState.carry` | `Matrix carry()` | The memory of the cell, or nothing when the cell keeps no memory. |
| `RecurrentState.hasCarry` | `bool hasCarry()` | Whether the cell keeps a memory of its own. |
| `RecurrentState.batchCount` | `int batchCount()` | The number of items of the batch. |
| `RecurrentState.channelCount` | `int channelCount()` | The number of hidden channels. |
| `RecurrentState.withHidden` | `RecurrentState withHidden(Matrix hidden)` | The same state with another answer. |
| `RecurrentState.withCarry` | `RecurrentState withCarry(Matrix carry)` | The same state with another memory. |

### `cell`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `CellKind` | enum | The families of recurrent cell: `Plain`, `Memory`, `Update`. |
| `rnnGateCount` | `int rnnGateCount(CellKind kind)` | The number of gates a family computes: one for the plain cell, four for the memory cell and three for the update cell. An unknown family is refused with `ArgumentException`. |

### `plain_cell`, `memory_cell` and `update_cell`

The three modules hold the arithmetic of the three families. Each of them
reads the numbers the step gives to the gates and the numbers the answer of
the step before gives to the gates, and answers the new state of the cell.
Their entry points carry the name of the bundle, because the bundle is
merged flat into the program that consumes it and a bare name could collide
with the name of another bundle.

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `rnnPlainCellStep` | `Matrix rnnPlainCellStep(Matrix inputPart, Matrix hiddenPart, float64[] inputBias, float64[] recurrentBias, int hiddenChannels)` | The new answer of the plain cell: the hyperbolic tangent of the step, the answer of the step before, the bias of the step and the bias of the answer. |
| `rnnMemoryCellStep` | `RecurrentState rnnMemoryCellStep(Matrix inputPart, Matrix hiddenPart, Matrix previousCarry, float64[] inputBias, float64[] recurrentBias, int hiddenChannels)` | The new answer and the new memory of the memory cell. The four gates are ordered input, forget, candidate and output. |
| `rnnUpdateCellStep` | `Matrix rnnUpdateCellStep(Matrix inputPart, Matrix hiddenPart, Matrix previousHidden, Matrix recurrentWeights, float64[] inputBias, float64[] recurrentBias, int hiddenChannels, bool resetsBeforeProjection)` | The new answer of the update cell. The three gates are ordered reset, update and candidate. The last argument says where the reset gate is taken: after the projection of the answer, or before it. The cell needs the weights of the projection of the answer, because the projection of the scaled answer is not the projection of the answer with the numbers of the reset gate multiplied into it. |

### `recurrent_layer`

The layer holds the parameters of one cell and runs that cell over the steps
of a sequence. Its parameters are four:

- the projection of the step: one row for every gate and every hidden
  channel, one column for every input channel;
- the projection of the answer of the step before: one row for every gate and
  every hidden channel, one column for every hidden channel;
- the bias of the step, one entry for every gate and every hidden channel;
- the bias of the answer, one entry for every gate and every hidden channel.

The two biases are kept apart, so a caller that holds a bias for the step
and a bias for the answer can set each of them where the cell of the family
reads it.

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `RecurrentLayer` | `construct(int inputChannels, int hiddenChannels, CellKind kind, bool backward = false, bool resetsBeforeProjection = false)` | A layer that takes the given number of input channels and answers with the given number of hidden channels. A non-positive number of channels is refused with `ArgumentException`. The parameters start at zero. The layer runs the steps from the first one to the last one, unless it is set to run them backwards. |
| `seededLayer` | `RecurrentLayer seededLayer(int inputChannels, int hiddenChannels, CellKind kind, RandomSource random, float64 spread, bool backward = false)` | A layer whose parameters are drawn from the random source. Every number is drawn from the range between minus the spread and the spread. |
| `RecurrentLayer.kind` | `CellKind kind()` | The family of cell the layer runs. |
| `RecurrentLayer.inputChannels` | `int inputChannels()` | The number of feature channels the layer reads. |
| `RecurrentLayer.hiddenChannels` | `int hiddenChannels()` | The number of channels the layer answers with. |
| `RecurrentLayer.gates` | `int gates()` | The number of gates the cell of the layer computes. |
| `RecurrentLayer.runsBackward` | `bool runsBackward()` | Whether the layer reads the steps from the last one to the first one. |
| `RecurrentLayer.resetsBeforeProjection` | `bool resetsBeforeProjection()` | Whether the reset gate of an update cell multiplies the answer of the step before the projection of that answer. |
| `RecurrentLayer.inputWeights` | `Matrix inputWeights()` | The projection of the step. |
| `RecurrentLayer.setInputWeights` | `void setInputWeights(Matrix weights)` | Sets the projection of the step. A matrix that does not fit the gates, the hidden channels and the input channels of the layer is refused with `ArgumentException`. |
| `RecurrentLayer.recurrentWeights` | `Matrix recurrentWeights()` | The projection of the answer of the step before. |
| `RecurrentLayer.setRecurrentWeights` | `void setRecurrentWeights(Matrix weights)` | Sets the projection of the answer. A matrix that does not fit the gates and the hidden channels of the layer is refused with `ArgumentException`. |
| `RecurrentLayer.inputBias` | `float64[] inputBias()` | The bias of the step. |
| `RecurrentLayer.setInputBias` | `void setInputBias(float64[] bias)` | Sets the bias of the step. A vector of the wrong length is refused with `LengthException`. |
| `RecurrentLayer.recurrentBias` | `float64[] recurrentBias()` | The bias of the answer. |
| `RecurrentLayer.setRecurrentBias` | `void setRecurrentBias(float64[] bias)` | Sets the bias of the answer. A vector of the wrong length is refused with `LengthException`. |
| `RecurrentLayer.step` | `RecurrentState step(Matrix input, RecurrentState state)` | The answer for one step. The state is the state the cell starts from, and the answer is the state the cell reaches. A step of the wrong shape, or a state that does not fit the layer, is refused. |
| `RecurrentLayer.forward` | `SequenceResult forward(Sequence sequence)` | The answer for a whole sequence. The state starts at zero. |
| `RecurrentLayer.forwardWithState` | `SequenceResult forwardWithState(Sequence sequence, RecurrentState initialState)` | The answer for a whole sequence, starting from a state the caller holds. A layer that runs a memory cell needs a state with a memory. |

### `bidirectional_layer`

The layer holds two layers: one reads the steps from the first one to the
last one, and the other reads them from the last one to the first one. Every
step of the answer holds the answer of both directions, joined by the rule of
the layer. The two directions have their own parameters, and the caller sets
them.

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `MergeMode` | enum | The rules that join the two directions: `Concatenate`, `Sum`, `Average`, `Multiply`. |
| `BidirectionalLayer` | `construct(int inputChannels, int hiddenChannels, CellKind kind, MergeMode mergeMode, bool resetsBeforeProjection = false)` | A layer with two directions. The parameters of both directions start at zero, and both directions take the reset gate of the update cell in the same place. |
| `BidirectionalLayer.forwardLayer` | `RecurrentLayer forwardLayer()` | The layer that reads the steps from the first one to the last one. |
| `BidirectionalLayer.backwardLayer` | `RecurrentLayer backwardLayer()` | The layer that reads the steps from the last one to the first one. |
| `BidirectionalLayer.mergeMode` | `MergeMode mergeMode()` | The rule that joins the two directions. |
| `BidirectionalLayer.outputChannels` | `int outputChannels()` | The number of channels every step of the answer holds. The two directions side by side hold twice the number of channels of one direction, and the other rules hold the number of channels of one direction. |
| `BidirectionalLayer.forward` | `SequenceResult forward(Sequence sequence)` | The answer for a whole sequence. Every step holds the answer of both directions, and the answer holds the final state of both directions. |

### `stacked_layer`

The stack reads a sequence with its first layer, and every layer after that
reads the answer of the layer before it.

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `StackedLayer` | `construct(RecurrentLayer[] layers)` | A stack of the given layers. A stack with no layer is refused with `ArgumentException`, and a layer that does not read the number of channels the layer below it answers with is refused with `ArgumentException`. |
| `StackedLayer.layerCount` | `int layerCount()` | The number of layers of the stack. |
| `StackedLayer.layerAt` | `RecurrentLayer layerAt(int index)` | One layer of the stack. |
| `StackedLayer.forward` | `SequenceResult forward(Sequence sequence)` | The answer for a whole sequence. Every layer starts at zero, and the answer holds the final state of every layer. |
| `StackedLayer.forwardWithStates` | `SequenceResult forwardWithStates(Sequence sequence, RecurrentState[] initialStates)` | The answer for a whole sequence, with every layer starting from a state the caller holds. A list of states that does not have one entry for every layer of the stack is refused with `LengthException`. |

## The cell arithmetic

The three families write the same three numbers: the answer of the layer, the
memory of the cell and the state the cell starts from.

The plain cell reads the step and the answer of the step before:

```
h = tanh(W x + U h + b)
```

The memory cell reads the step, the answer of the step before and the memory
of the step before, and it keeps a memory of its own:

```
i = sigmoid(W_i x + U_i h + b_i)      the input gate
f = sigmoid(W_f x + U_f h + b_f)      the forget gate
g = tanh(W_g x + U_g h + b_g)         the candidate
o = sigmoid(W_o x + U_o h + b_o)      the output gate
c = f c + i g                         the new memory
h = o tanh(c)                         the new answer
```

The update cell reads the step and the answer of the step before:

```
r = sigmoid(W_r x + U_r h + b_r)      the reset gate
z = sigmoid(W_z x + U_z h + b_z)      the update gate
n = tanh(W_n x + b_n + r (U_n h))     the candidate
h = (1 - z) n + z h                   the new answer
```

The rows of the projections and of the biases are ordered input, forget,
candidate and output for the memory cell, and reset, update and candidate for
the update cell. Every gate holds one row of numbers for every hidden
channel.

The reset gate of the update cell has two places, and the layer says which
of the two it wants. With the reset taken after the projection, the reset
multiplies the numbers the projection of the answer produced, and the bias of
the answer is inside the reset:

```
n = tanh(W_n x + b_n + r (U_n h + b_n))
```

With the reset taken before the projection, the reset multiplies the answer
of the step before, the projection reads the scaled answer, and the bias of
the answer is outside the reset:

```
n = tanh(W_n x + b_n + U_n (r h) + b_n)
```

The two forms answer the same when every channel of the reset gate holds the
same number, and they differ as soon as the reset gate differs from one
channel to the next. The cell therefore needs the weights of the projection
of the answer and not only the numbers that projection produced: the scaled
answer has to be projected, and the projection of the scaled answer is not
the projection of the answer with the numbers of the reset gate multiplied
into it.

## Build and test

The compiler is the bootstrap compiler in `silverc-rs`. The manifests live at
the project root, one per artifact: `rnn.srp` builds the bundle and
`rnn_checks.srp` builds the check program. A manifest may not name a path
outside its own project root, so the numeric core is vendored under `deps/`
and the copy is refreshed when that bundle is rebuilt.

```powershell
# rebuild the numeric core and publish it into this project
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\ndarray\ndarray.srp"
Copy-Item "E:\silver\artificial\ndarray\ndarray.qs" "E:\silver\artificial\rnn\deps\ndarray.qs" -Force

# rebuild the bundle
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\rnn\rnn.srp"

# compile and run the checks
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\rnn\rnn_checks.srp"
Set-Location "E:\silver\artificial\rnn\tests"
& ".\output\rnn_checks.exe"
```

Notes on the build:

- **The bundle build is not the validation gate.** Packing a bundle parses
  each module and refuses to write a bundle whose module does not parse, but
  it does not type-check the library's own imports. The check project is the
  real gate - it loads the bundle, resolves the module imports, type-checks
  the whole program, and produces the executable.
- The check program imports the exception names itself because the
  self-hosted compiler does not carry a bundle's standard-library import to
  the consumer (`language gaps/bundle_standard_library_dependency.md`).
- The interpreter reads the check program through its manifest:
  `& "E:\silver\silveri\silveri.exe" "E:\silver\artificial\rnn\rnn_checks.srp"`.

## Validation performed

`tests/rnn_checks.sr` is the check program for this bundle. It asserts every
value it prints, so a run that ends with exit code `0` means every
expectation held. The expected values were worked out by hand from the
formulas above, not taken from a reference implementation.

| Area | What is checked |
| --- | --- |
| Sequence | The number of steps, items and channels, the cell of a step, the real length of every item, whether the items all have the same length, whether an item takes part in a step, and the lengths of every item. |
| Plain cell | The answer of the first step and of the second step, the final state, and that the plain cell keeps no memory and has one gate. |
| Memory cell | The answer of the first step and of the second step, the final memory, and that the memory cell keeps a memory and has four gates. |
| Update cell | The answer, and that the update cell keeps no memory and has three gates. |
| Reset gate | The two places of the reset gate are told apart by the bias of the answer, and the layer says where the reset is taken. |
| Reset gate with many channels | That the two places of the reset gate answer different numbers when the reset gate differs from one channel to the next. |
| Padding | The answers of the item that has every step and of the item that has one step, and that the short item keeps its answer in the last step and in the final state. |
| Padding in the backward direction | That the backward direction reads the last step first, and that the short item holds the state the direction started with at the padded steps and its own answer at the steps it takes part in. |
| Bidirectional layer | The answer of both directions at both steps, the final state of both directions, and that the two directions side by side hold two channels. |
| Joining the directions | The sum of the two directions and the number of channels it holds. |
| Stack | The answer of the stack, the final state of every layer of the stack, and the number of layers. |
| One step at a time | The state a sequence leaves behind, the answer of the step that follows that sequence, and that a memory cell refuses a state without a memory. |
| Seeded parameters | The shape of the projections, the length of the bias, that every drawn number stays inside the spread, that the drawn numbers are not all zero, that the same seed draws the same numbers, and that two different seeds draw different numbers. |
| Refusals | Steps of a different shape, a length beyond the number of steps, a projection that does not fit the layer, a bias that does not fit the layer, and a sequence with the wrong number of channels. |

The compiler results:

| Engine | `rnn_checks` |
| --- | --- |
| bootstrap compiler | passes |
| self-hosted compiler | fails only at the check that relies on a constructor refusing bad input |
| interpreter | passes |

The self-hosted exception is the recorded constructor-throw defect in
`language gaps/constructor_exception_handling.md`; it affects the same kind of
check in the convolutional and the graph-network bundles.

Three compiler behaviors shaped the code and the checks, and all three are
recorded under `artificial/language gaps/`:

- a bundled class whose constructor has a default parameter with an array
  value is miscompiled by the self-hosted compiler when the argument is
  omitted, so the sequence takes its lengths explicitly and the uniform
  sequence has its own factory
  (`language gaps/bundled_default_parameter.md`);
- a bundled static method is not called correctly by every engine, so the
  seeded factory is a module-level function and not a static method of the
  layer (`language gaps/bundled_static_method_dispatch.md`);
- a `new` expression whose arguments do not fill the constructor is not
  refused, and the missing argument is filled with zero, so every call in the
  check program passes every argument
  (`language gaps/constructor_argument_count.md`).

## Known limitations

- **Inference only.** The parameters are set by the caller, or drawn from a
  random source with the caller's spread. There is no gradient, no
  optimizer, no loss and no training loop.
- **One numeric type.** Everything is `float64`. There is no `float32`.
- **Two dimensions of the data.** A sequence is a batch of steps, and every
  step is a matrix. There is no rank-four tensor, no view, no slice with
  strides and no shape vector.
- **The padding is at the end.** The steps beyond the real length of an item
  are at the end of the sequence. A sequence whose items start at different
  steps is not represented.
- **The backward direction reads the same steps.** The layer that runs
  backwards reads the steps of the same sequence from the last one to the
  first one; it does not build a second sequence.
- **No removal of components.** Nothing is removed between the layers of a
  stack. That is a layer-3 capability, and this bundle is inference only.
- **No model-file loading.** The parameters must be written value by value.
  The model-file and safe-weight formats are separate libraries.
- **No dimension checks in the numeric core.** `Matrix.at` and `Matrix.set`
  index a flat buffer without checking the row and the column. Every entry
  point in this bundle validates its shapes before reaching them; a caller
  that uses `planes()` directly takes on that obligation.
- **No GPU path.** The device kernels of an application are not part of this
  bundle and are not reachable through it.
- **Not every architecture.** The families here are the recurrent families.
  The networks that read a sequence with a transformer, with a state-space
  model or with a liquid cell are separate libraries, and they compose the
  same numeric core.

## Ownership notes and future work

- The dense numeric core stays the single owner of the dense storage, the
  matrix product, the logistic curve, the hyperbolic tangent and the seeded
  random source. A new recurrent layer that needs one of them calls that
  bundle.
- The three cell modules are the single owner of the cell arithmetic. A
  network family that needs a recurrent cell calls these modules rather than
  writing another set of gates.
- The recurrent layer owns the loop over the steps, the padding rules and the
  state handling. The bidirectional layer and the stack own only the order of
  the steps and the way the answers are joined.
- **The reset gate of the update cell has two forms, and the layer runs the
  one the caller asks for.** The two forms answer the same when the reset
  gate is the same in every channel, and they differ as soon as it is not. A
  future owner may settle on one form and drop the other.
- **Parameter initialization is not owned here.** The rule that spreads a
  matrix over a range belongs to the shared layer foundation (layer 3 of the
  architecture), and that foundation does not exist yet. This bundle
  therefore takes its parameters from the caller and offers a seeded factory
  that uses the caller's random source and spread.
- Capabilities not written here but belonging to this family later: the
  removal of components between the layers of a stack, the projections of a
  memory cell, the packing of sequences of different lengths into one step
  axis, and the training state.

## Study record

The behaviour of this bundle was studied through the migrator. The study
ports, their provenance and their limitations are recorded in
[`temporary ports/recurrent networks/`](../temporary%20ports/recurrent%20networks/README.md).
Every port is study material: no upstream source was copied into this bundle,
and every formula here was written again in Silver.
