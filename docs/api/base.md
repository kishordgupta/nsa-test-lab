# Base classes

`BaseDetector` defines the public methods and follows PyOD's `BaseDetector`.
`BaseNSA` adds feature scaling and the native non-self decision.
`BaseSphereNSA` is the template for detectors made of spheres. See
[Write your own detector](../development/extending.md) for how to use them.

```{eval-rst}
.. currentmodule:: nsa_test_lab

.. autosummary::
   :toctree: generated
   :nosignatures:

   BaseDetector

.. currentmodule:: nsa_test_lab.models

.. autosummary::
   :toctree: generated
   :nosignatures:

   BaseNSA
   BaseSphereNSA
```
