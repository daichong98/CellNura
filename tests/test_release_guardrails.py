from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from cellnura_release.features import read_image, validate_image_references
from cellnura_release.paths import project_root
from cellnura_release.training import split_roles


class TrainingInputs(unittest.TestCase):
    def test_array_positions_are_not_silently_truncated(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"images.npy"
            np.save(path,np.zeros((2,4,4,3),np.uint8))
            for bad in [-1,0.5,np.inf]:
                row=pd.Series({"path":"images.npy","array_index":bad})
                with self.assertRaises(ValueError):read_image(row,Path(directory),{})

    def test_alias_image_ids_cannot_hide_same_tile(self):
        frame=pd.DataFrame([{"image_id":"train_a","path":"images.npy","array_index":0},
                            {"image_id":"val_b","path":"images.npy","array_index":0}]).set_index("image_id")
        with self.assertRaisesRegex(ValueError,"same physical tile"):
            validate_image_references(frame,Path("."),{"train_a","val_b"})

    def test_external_training_manifest_materializes_existing_validation(self):
        expected={"CoNSeP":{"train":22,"val":5,"test":14},"CRCHisto":{"train":68,"val":12,"test":20}}
        for ds,counts in expected.items():
            roles=split_roles(project_root()/"artifacts/training_split_manifest.csv",ds)
            self.assertEqual({k:len(v) for k,v in roles.items()},counts)
            self.assertFalse(roles["train"]&roles["val"])
            self.assertFalse((roles["train"]|roles["val"])&roles["test"])

if __name__=="__main__":
    unittest.main()

