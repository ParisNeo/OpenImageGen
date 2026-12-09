
Coding guide
============

This guide is for developers who maintain or extend the OpenImageGen codebase.
It explains how the runtime is layered, how a request flows end to end, and how
to add new model adapters, workflow nodes, and persistence backends without
breaking existing contracts.

For installation and user-facing usage see :doc:`installation`,
:doc:`quickstart`, and :doc:`models`. For the HTTP surface see :doc:`api`.

Architecture at a glance
------------------------

OpenImageGen is a layered service. Dependencies point downward; upper layers may
import lower ones but never the reverse.

.. code-block:: text

   ┌──────────────────────────────────────────────────────────────┐
   │ app.py          FastAPI routes, auth deps, WebSocket, static   │
   └───────────────┬───────────────────────────────────────────────┘
                   │ calls
   ┌───────────────▼───────────────────────────────────────────────┐
   │ service.py      Job orchestration, model lifecycle, artifacts  │
   └───────┬───────────────────────┬───────────────────────────────┘
           │ uses                  │ uses
   ┌───────▼────────┐     ┌────────▼─────────┐   ┌──────────────────┐
   │ models/         │     │ workflow.py +     │   │ jobs.py auth.py  │
   │ BaseModelAdapter│     │ nodes/            │   │ config.py        │
   └─────────────────┘     └───────────────────┘   └──────────────────┘

Module responsibilities
-----------------------

``openimagegen/app.py``
   ASGI application. Declares every route, the ``lifespan`` startup/shutdown
   hook (builds the :class:`~openimagegen.service.ImageGenService`, starts the
   periodic cleanup task), authentication dependencies, artifact URL signing,
   static file serving, and the WebSocket endpoint. Routes are thin: they
   validate input, resolve the caller, and delegate to the service.

``openimagegen/service.py``
   :class:`~openimagegen.service.ImageGenService` owns the model cache, the
   per-user worker pool, upload/mask storage, generation entry points, LoRA and
   scheduler application, artifact saving, and retention cleanup. If logic
   touches a pipeline or a job lifecycle, it belongs here.

``openimagegen/models/``
   Adapter registry (:mod:`openimagegen.models.registry`) plus one module per
   model family. Each family subclasses
   :class:`~openimagegen.models.base.BaseModelAdapter` and declares a unique
   ``type_name``.

``openimagegen/nodes/``
   Public node API (:mod:`openimagegen.nodes.base`), the node registry
   (:mod:`openimagegen.nodes.registry`), built-in nodes (``builtin.py``,
   ``extra.py``), OpenAI-compatible nodes, and subworkflow nodes.

``openimagegen/workflow.py``
   Graph validation (reference parsing, cycle detection), dependency ordering,
   execution, request compilation for generation, subworkflow execution, and
   redaction of secrets from stored history.

``openimagegen/jobs.py``
   :class:`~openimagegen.jobs.JobStore` abstraction with in-memory and SQLite
   backends selected by :func:`~openimagegen.jobs.create_job_store`.

``openimagegen/auth.py``
   :class:`~openimagegen.auth.AuthManager`: API-key resolution, user records,
   quota windows, and concurrency accounting. Backs the
   ``get_current_user`` dependency in ``app.py``.

``openimagegen/config.py``
   Config discovery, layered merge, TOML persistence, Hugging Face environment
   application, and model-cache migration.

``openimagegen/static/``
   Browser code: the Studio editor, workflow editor, settings page, onboarding
   tour, GGUF catalog, and download center. These consume the REST + WebSocket
   API only; they hold no server logic.

Request lifecycle
------------------

A text-to-image request travels the following path:

1. **Routing** — a route in ``app.py`` (e.g. ``submit_job``) receives the Pydantic
   request model and the resolved :class:`~openimagegen.auth.UserContext`.
2. **Submission** — the route calls
   :meth:`~openimagegen.service.ImageGenService.submit_generation`, which builds
   a ``JobStatus`` and stores it through the ``JobStore``.
3. **Worker dispatch** — ``_submit_worker`` schedules the job on the bounded
   per-user pool, honouring the user's ``max_concurrent`` quota.
4. **Model load** — ``ensure_model_loaded`` resolves the adapter from the
   registry, builds the pipeline (or reuses a cached one), and records state.
5. **Generation** — the service calls the adapter's ``generate`` (or
   ``generate_img2img`` / ``generate_inpainting``) with a progress callback.
6. **Artifacts** — returned images are saved to the output folder, embedded with
   PNG metadata, and exposed via signed download URLs; the job is finalized and
   status is pushed to any subscribed WebSocket clients.
7. **Cleanup** — the periodic ``_periodic_cleanup`` task removes expired jobs and
   old uploads according to the retention policy.

Adding a model adapter
----------------------

1. Create a module under ``openimagegen/models/`` (e.g. ``myfamily.py``).
2. Subclass :class:`~openimagegen.models.base.BaseModelAdapter`, set a unique
   ``type_name``, and decorate the class with the registry:

   .. code-block:: python

      from .base import BaseModelAdapter
      from .registry import get_registry

      @get_registry().register
      class MyFamilyAdapter(BaseModelAdapter):
          type_name = "myfamily"

          def load_pipeline(self, model_name, cache_dir, dtype, device):
              from diffusers import MyFamilyPipeline
              pipe = MyFamilyPipeline.from_pretrained(
                  model_name, torch_dtype=dtype, cache_dir=cache_dir
              )
              return self.apply_optimizations(pipe, device)

          def download_weights(self, model_name, cache_dir, progress_callback=None):
              from huggingface_hub import snapshot_download
              snapshot_download(model_name, cache_dir=cache_dir)

          def generate(self, pipeline, prompt, **kwargs):
              return pipeline(prompt=prompt, **kwargs).images

          def get_default_params(self):
              return {"num_inference_steps": 30, "guidance_scale": 7.0}

3. Import the module in ``openimagegen/models/__init__.py`` so registration runs
   at package import time.
4. Add the model to ``config.toml`` (or via the Settings UI) with
   ``type = "myfamily"``.

Capability overrides
~~~~~~~~~~~~~~~~~~~~

Base capabilities default to "unsupported". Override the ``supports_*`` methods
(``supports_negative_prompt``, ``supports_img2img``, ``supports_inpainting``,
``supports_lora``, ``supports_controlnet``) only where the family genuinely
supports them — the UI and request validation read these flags.

.. note::
   Adapters that receive a legacy ``callback`` from the service must route it
   through ``diffusers``' ``callback_on_step_end`` (see the FLUX adapter). Modern
   Diffusers rejects the legacy ``callback`` / ``callback_steps`` keyword on
   ``__call__``; passing unsupported kwargs aborts generation.

Adding a workflow node
----------------------

Nodes subclass :class:`~openimagegen.nodes.base.BaseWorkflowNode` and declare a
:class:`~openimagegen.nodes.base.NodeSpec` (ports + fields). See
:doc:`plugins` for the full example. Key rules:

* Return a dict containing **every** declared output slot.
* Mark credential fields with ``secret=True`` so history redacts them.
* Call ``context.checkpoint()`` before and after long operations so cancellation
  is cooperative.

Built-in nodes live in ``builtin.py`` / ``extra.py`` and are imported from
``openimagegen/nodes/__init__.py``. Community nodes are discovered by
:meth:`~openimagegen.nodes.registry.NodeRegistry.load_plugins`.

Job persistence
---------------

:class:`~openimagegen.jobs.JobStore` is an object store keyed by
``job.job_id``. Two backends exist:

* :class:`~openimagegen.jobs.InMemoryJobStore` — default, identity-preserving,
  transient across restarts.
* :class:`~openimagegen.jobs.SqliteJobStore` — WAL-mode SQLite, namespace-scoped
  by ``store_name``, serialising jobs with ``JobStatus.model_dump_json`` and
  tracking ``created`` / ``expires`` columns so ``list_expired`` matches the
  in-memory ``expires_at < now`` semantics.

Select the backend in ``config.toml``:

.. code-block:: toml

   [jobs]
   backend = "sqlite"          # or "memory"
   path = "jobs.sqlite3"       # relative to the config file by default

To add a backend, implement the ``JobStore`` ABC and extend
:func:`~openimagegen.jobs.create_job_store`.

Authentication
--------------

:class:`~openimagegen.auth.AuthManager` supports two modes:

* **Single-user / local** (default, ``enabled = false``): the local caller is a
  silent administrator, so no key is required.
* **Multi-user** (``enabled = true``): ``X-API-Key`` / ``Bearer`` tokens resolve
  via ``AuthManager.resolve``; quotas and per-user concurrency are enforced.

When adding an admin-only route, depend on the ``_require_admin`` helper; when
adding a user-scoped route, verify job ownership with ``_check_job_access``.

Configuration
-------------

``config.py`` resolves config from search paths, merges layered sources, and
persists with :func:`~openimagegen.config.save_config`. Defaults defined in
``config.py`` are the source of truth — keep them consistent with the defaults
in ``app.py`` (the no-auth branch) and ``auth.py``. In particular,
``anonymous_is_admin`` must default to ``True``; changing it demotes the local
caller and produces 403s on admin endpoints.

Testing
-------

* Run the suite with ``python -m pytest``. Heavy generation/download tests are
  separated from fast unit tests; workflow tests use mocked transport and need
  no GPU.
* Add focused tests for graph compilation, adapters, and request validation.
* ``tests/test_new_model_adapters.py`` is the template for asserting a new
  adapter registers and reports the expected capabilities.

Conventions
-----------

* Keep routes thin; push orchestration into the service.
* Never log credentials; redact secret node fields in history.
* Validate dimensions, file paths, downloads, and user-supplied remote settings.
* Restore cached model state after request-scoped LoRA or scheduler changes.
* Update this guide and :doc:`api` when adding routes, config keys, or nodes.
~~~~~~~~~~~~~~~~~~~~
