# Goal

Inspired by Karpathy's nanoGPT, nanoSim uses one compact PhysX-style engine, `nanophysx`, for stable, accurate robotics simulation. For each combination of solver (PGS or TGS) and contact response mode, we train an RL policy to pinch, lift, and hold a cube.

## Guidelines

Follow these guidelines to the letter. If there's anything you or the current codebase disagrees with, bring it to user's attention immediately.

### 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:

- Unless the user says, "go ahead and make these surgical edits", you shouldn't edit anything.
- You should always ask questions. I don't care how simple the task is. Always question before coding.
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Codebase quality and simplicity

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.
- Comments should be brief, concise, and to the point. It should tell the user what the code does w/o user any having to figure it out line-by-line. No special characters allowed.
- Don't want to optimize for a production-grade physics engine performance optimization.
- All constants or values a variable is going to take during runtime should come from a single source of truth like a yaml file.
- nanoSim is an educational codebase. We will not use fancy/advanced C++/Python API/features/data structures.
- Every file, regardless of the programming language used, should be written **semantically, syntactically, readability, close to high-level Python for clarity**. This is extremely **important**. For instance, think of writing a piece of code in python and find the closest C++ equivalent which preserve python's semantics. A dummy with basic programming should understand how nanoSim works.

Ask yourself: "Would a senior engineer say this is overcomplicated?". If yes, simplify.

#### Language-specific rules

Python:

- Use dictionaries, lists, tuples, functions, and ordinary classes. Use a class only when it owns state used by its methods.
- Do not add dataclasses, NamedTuple, SimpleNamespace, custom wrapper types, typing imports, or type annotations unless the user approves a demonstrated need.
- Let import, parsing, configuration, and backend errors propagate. Use `try/except` only when the requested behavior can recover from the error.
- Use one internal data schema with direct field or dictionary access. Do not add `.get()` defaults, `getattr`, `hasattr`, import fallbacks, or compatibility paths for data controlled by this repository.
- Every `if`, `elif`, and `else` must represent required runtime behavior, a physical condition, or validation of external input.

C++:

- Prefer plain structs for data and free functions for algorithms. Use a class only when it owns mutable state used by its methods.
- Do not add inheritance, factories, registries, template abstractions, optional or variant wrappers, exception handling, or custom result types unless the current physics algorithm requires them.
- Core physics code should report failure through the existing status result. Do not catch and replace errors in the binding layer unless recovery is required.
- Keep branches tied to supported physics or solver behavior. Do not add fallback or legacy paths without approval.

Before finishing, inspect every edited or newly created file for these patterns. Remove each unnecessary occurrence and report any occurrence that must remain.

### 3. Surgical Changes

**Touch only what you must. Clean up only your own mess. Don't break the working physics.**

When editing existing code:

- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it. Dead code by definition means code that's never executed or is unused.

When your changes create orphans:

- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.
- Always check for stale code and mention it to the user. Stale code by definition means code that's outdated.
- A piece of code can be both stale and dead code.
- Legacy/backward compatible code should only be kept if the user allows it.

The test: Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:

- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

### 5. Tests

**Tests are proofs that specific components of the system are working. Hence, by definition, they shouldn't be bloated, and instead should be clear and standardized.**

- Start writing tests only when the user tells you to.
- Tests should not be created for the sake of testing and creating tests. Creating artificial scenarios that don't exist in real-world scenarios is pointless.
- Don't create redundant checks, if you know that a loop is going to run k times, there is no need to run checks to see if total loop counter is indeed k.
- A single, general, simple test is better than testing many unit tests. Only when absolutely needed, we can dive into specific unit tests.
- While writing/editing test cases, no hardcoding of values to parameters/fields. That is cheating. You should create a single file containing your source of truth.
- Don't use different variable names for the same physical quantity across tests. That is not generalizable and scalable.
- Visualization scripts should be uniform in terms of how it looks to the user. This could be something as simple as whether there are markers, axes are labeled, or units are correctly defined.
- Units should match across all tests.
- You don't need to visualize images/simulation. You just need to create the script and run static tests. The user will visualize and let you know if any improvement is needed.

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

### 6. Codebase cleanup and distill

"Possibly the most common error an engineer can make is to optimize a thing that should not exist" - Elon Musk

1. Make the requirements less dumb - question the question.

- Similar to Framestorming, the first step of this process involves challenging and questioning the requirements, no matter who gave them to you.

2. Delete parts or process.

- Next, try to start from the core and add when required. Resist the urge to add things ‘just in case’.

3. Simplify and optimise.

- Now you’re answering the right question and have stripped it to the core you can begin to optimise what you have.

4. Accelerate cycle time.

- Again, knowing you’re moving in the right direction, its time to iterate faster.

5. Automate.

- Finally, consider how to automate processes moving forward.

While following the above 5 step process, don't delete any feature unless the user approves it.

### 7. Rules for parity check with original physics engine

1. Exact API matching is unnecessary.

2. Feature differences fall into two categories below. Run stress tests for each finding in 2(a) and 2(b) before building the parity report:
    - (a) Features present in nanoSim but absent from PhysX, potentially incorrect approaches or arbitrary features that happen to work.
    - (b) Algorithmic or mathematical errors, bugs, or defects, if any.
    Within each category, review findings in physics-pipeline order: collision detection and contact generation → manifold update → all constraint preparation → solver iterations → integration → dynamics and kinematics updates.
    Explain every finding using separate “now” and “after” pipeline flows: A → B → C → D → ..., where each step can represent an input, output, or process. These flows may describe code, mathematical formulas, or anything else, and may stand alone.

3. Based on tests run, fix recommendations for 2(a) and 2(b) must come directly from and align with PhysX, rather than being your own proposals.
4. Exclude features listed in [out_of_scope.md](out_of_scope.md) from the analysis.
5. Omit features and behavior already shared by both implementations.
6. Keep the report structure simple and explain findings plainly without omitting details.

Lastly, whenever you explain anything to the user, explain it in simple terms without hiding the details.
