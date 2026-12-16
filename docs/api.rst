.. include:: links.rst

================
Developers - API
================

The *NiPreps* community and contributing guidelines
---------------------------------------------------
*fMRIPost-rapidtide* is a *NiPreps* application, and abides by the
`NiPreps Community guidelines <https://www.nipreps.org/community/>`__.
Please, make sure you have read and understood all the documentation
provided in the `NiPreps portal <https://www.nipreps.org>`__ before
you get started.

Setting up your development environment
---------------------------------------
We believe that *fMRIPost-rapidtide* must be free to use, inspect, and critique.
Correspondingly, you should be free to modify our software to improve it
or adapt it to new use cases and we especially welcome contributions to
improve it or its documentation.

We actively direct efforts into making the scrutiny and improvement processes
as easy as possible.
As part of such efforts, we maintain some
`tips and guidelines for developers <https://www.nipreps.org/devs/devenv/>`__
to help minimize your burden if you want to modify the software.

Internal configuration system
-----------------------------

.. automodule:: fmripost_rapidtide.config
   :members: from_dict, load, get, dumps, to_filename, init_spaces

Workflows
---------

.. automodule:: fmripost_rapidtide.workflows.base
.. automodule:: fmripost_rapidtide.workflows.rapidtide
.. automodule:: fmripost_rapidtide.workflows.delays
   :members: init_combine_delays_wf

Combining delay maps across runs
--------------------------------

.. automodule:: fmripost_rapidtide.utils.delays
