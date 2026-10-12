# Third party notices

## CTGAN and TVAE components

FG uses the [CTGAN package](https://github.com/sdv-dev/CTGAN) maintained by
DataCebo, Inc. The tested dependency, CTGAN 0.12.1, declares BUSL-1.1 in its
package metadata. Its complete license is retained in
[`licenses/CTGAN_LICENSE`](licenses/CTGAN_LICENSE), with the
[versioned upstream source](https://github.com/sdv-dev/CTGAN/blob/v0.12.1/LICENSE).

The following files import, adapt, or follow upstream implementations:

- `src/ctgan_core.py`: transformer/sampler imports, activation, and conditional loss.
- `src/train_ctgan.py`: CTGAN-family training flow.
- `src/tvae_official.py`: TVAE encoder, decoder, and reconstruction loss.

Applicable upstream copyright and license terms are not superseded by a
license for original FG code. Version 0.12.1 identifies the tested dependency;
the original source tag for adapted portions was not recorded and must be
verified before redistribution. This notice does not resolve that provenance
gap or grant permission beyond the applicable upstream terms.

## TabDDPM diffusion components

`src/mixed_diffusion.py` adapts the mixed Gaussian and multinomial diffusion
implementation from [yandex-research/tab-ddpm](https://github.com/yandex-research/tab-ddpm).
The direct upstream project uses MIT, copyright 2022 Akim Kotelnikov; its
complete notice is retained in [`licenses/TABDDPM_LICENSE`](licenses/TABDDPM_LICENSE).
The adaptation integrates FG denoisers and simplifies the upstream process.

The upstream source also credits OpenAI guided-diffusion and
ehoogeboom/multinomial_diffusion. The OpenAI MIT notice is retained in
[`licenses/GUIDED_DIFFUSION_LICENSE`](licenses/GUIDED_DIFFUSION_LICENSE).
No explicit license was found for the latter upstream project; do not infer
a separate permissive grant for it. Review the provenance of adapted portions
before publishing a redistributed release.

## Other dependencies and data

Other dependencies retain their respective licenses. External datasets are
not relicensed as FG code; acquisition notes are in `Data/README.md`.

## FG release license

Original FG contributions are licensed under Apache-2.0; see `LICENSE` and
`NOTICE`. This grant does not supersede the applicable licenses of adapted
third-party portions, dependencies, or datasets.
