# Atlas download manifest

`manifest.json` is a JSON array. Each entry describes one downloadable atlas/template:

| key | meaning |
|-----|---------|
| `name` | human-readable atlas name |
| `url` | canonical, stable source URL |
| `sha256` | hex SHA-256 of the downloaded file (verified at setup) |
| `size` | expected size in bytes (informational) |
| `dest` | path under the cache dir to write the file to |
| `license` | license short name |
| `citation` | how to cite the atlas |

`glym setup` downloads each entry to the cache dir, verifies its `sha256`, and refuses
to proceed on a mismatch. Compute a new entry's checksum with:

    curl -L -o atlas.nii.gz "<url>" && sha256sum atlas.nii.gz && stat -c%s atlas.nii.gz

The default manifest ships empty: the core pipeline's atlases arrive with iDIO
(`glym setup` -> `download_idio`). Add entries only for atlases obtained separately.
