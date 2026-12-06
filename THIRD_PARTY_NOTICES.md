# Third-party notices

## TA-Lib 0.8.4

Distribution: `TA-Lib==0.8.4` (import: `talib`).
Python wrapper source: https://github.com/ta-lib/ta-lib-python
Underlying C library source: https://github.com/TA-Lib/ta-lib
Author attribution from wheel METADATA: John Benediktsson.
Wrapper license: BSD-2-Clause, reproduced below from the installed wheel's
`ta_lib-0.8.4.dist-info/licenses/LICENSE`. That file supplies no copyright
holder/year line; none is inferred here. The underlying TA-Lib C library has
its own BSD license; retain its upstream notices when redistributing it.

Verified binary-only installation in a disposable Windows CPython 3.12.4
environment: distribution version `0.8.4`, wheel tag
`cp312-cp312-win_amd64`, exactly 61 Pattern Recognition functions. No source
build was used. The v2 catalog records their public CDL identifiers and display
names from the installed registry. No detector algorithm is copied, executed
by loading, or certified by inclusion in the catalog.

```text
BSD 2-Clause License

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Bulkowski taxonomy titles

Author: Thomas N. Bulkowski. Source: https://www.thepatternsite.com/mybooks.html
Work: *Encyclopedia of Chart Patterns, Third Edition*, contents chapters 2-76
inclusive, inspected December 5, 2026. Exactly 75 chapter titles supply the
chart taxonomy in `classic-crypto-v2.json`. Source chapter numbers and the
author-primary URL accompany every entry. Display names preserve the source
titles, removing only registered-trademark symbols and trailing new-edition
asterisks. IDs normalize those titles to lowercase underscore-separated names.

These entries are `catalog_only`: they are not implemented detectors. No
descriptions, identification rules, statistics, prose, or images are reproduced.
No license to the book or website's protected material is asserted.
The source attributes AB=CD PATTERN, BAT PATTERN, BUTTERFLY PATTERN, and CRAB
PATTERN as registered trademarks of Scott Carney, and Wolfe Wave as a registered
trademark of Bill Wolfe. Internal removal of symbols does not imply ownership.

## ta_patterns 1.2.2

Historical schema-v2 provenance only. Passive compatibility reads and reports
stored schema-v2 evidence without rescanning or rewriting its original bytes.
This package is no longer a dependency or runtime; the active catalog uses TA-Lib.

Distribution: `ta-patterns==1.2.2` (import: `ta_patterns`).
Source: https://github.com/AdventuresInDataScience/ta_patterns
Source revision inspected: `eed8a37fa931f664a3322656363b667438bde338`.
Wheel SHA-256: `f762c209e9e1bf2fc4d9ecaed5d9f5556e09b3db2d492897af4080cd81e51c55`.
Author attribution: ta_patterns contributors.
License: MIT.

Historically verified against 1.2.2 wheel METADATA: Name `ta_patterns`,
Version `1.2.2`, Author `ta_patterns contributors`, License `MIT`, and
Source project URL above. Package `__version__` reported `1.2.2`.
The wheel contains no LICENSE file or copyright-holder notice; no
copyright year or holder is inferred here. Registry names, direction sets,
public signatures, and module provenance informed the retired classic-crypto-v1
catalog. No detector algorithm is copied. The v1 executable catalog,
certification runtime, and certification artifacts have been removed.

The source tree and wheel do not include a standalone license text or a
copyright-holder notice. This notice therefore records the package metadata
without inventing missing attribution. Consult the upstream project before
redistributing the dependency outside its published wheel.
