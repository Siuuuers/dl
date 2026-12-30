"""One synthetic integration fixture for exact coverage and aggregate privacy."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_rotation_visual_r149 as audit


def fixture():
    digest = "a" * 64
    protocol = {"panel": {"per_photo_front_counts": [3, 0], "fronts": 3,
                           "complete_known_pairs": 1, "incomplete_fronts": 2},
                "views": {"clockwise_angles_degrees": [-20, 0, 20],
                          "source_size_width_height": [1280, 720],
                          "canvas_size_width_height": [1472, 1472]}}
    xyxy = [100.125, 200.125, 110.125, 210.125]
    metadata, reviews = [], []
    for photo, n in [("P01", 3), ("P02", 0)]:
        meta = {"panel_label": photo, "source_id": "secret_camera_287_" + photo,
                "source_image_file": "private-capture-" + photo + ".png",
                "image_sha256": digest, "decoded_rgb_sha256": digest, "label_sha256": digest,
                "source_fronts": n, "source_known_endpoints": 3 if n else 0, "target_records": []}
        review = {key: value for key, value in meta.items() if key not in {"target_records", "source_known_endpoints"}}
        review.update(known_endpoints=meta["source_known_endpoints"],
                      original_raw_inspected_before_overlays=True,
                      full_canvas_raw_and_proxy_rasters_inspected=list(audit.VIEWS),
                      original_full_frame_sweep={"definite_omissions_found": 0,
                                                 "definite_duplicates_found": 0,
                                                 "competing_ownership_found": 0},
                      photo_training_status="eligible_approximate_proxy" if n else "eligible_empty_view",
                      hold_views=[], fixed_quantitative_rows_zero_based=list(range(n)), records=[],
                      notes="PRIVATE_NOTE_DO_NOT_EXPORT", evidence="/secret/camera/project/photo.png")
        for row in range(n):
            known = 2 - row
            points = [[100.125, 210.125, 2] if known else [0., 0., 0],
                      [110.125, 210.125, 2] if known == 2 else [0., 0., 0]]
            meta["target_records"].append({"row_zero_based": row, "views": [
                {"view": v, "bbox_xyxy": xyxy[:], "keypoints": deepcopy(points),
                 "raster_size_width_height": [1280, 720] if v == "original" else [1472, 1472]}
                for v in audit.ALL_VIEWS]})
            record = {"row_zero_based": row, "inspection_completed": True,
                      "source_identity_support": "supported", "known_endpoint_count": known,
                      "unknown_slots": [i for i, p in enumerate(points) if not p[2]], "views": []}
            for view in audit.VIEWS:
                nominal = xyxy[:] if row == 0 else [xyxy[0], None, xyxy[2], xyxy[3]] if row == 1 else [None] * 4
                complete = row == 0
                q = {"nominal_visible_front_xyxy": nominal,
                     "plausible_boundary_intervals_xyxy": [[v - .5, v + .5] if v is not None else None for v in nominal],
                     "nominal_minus_proxy_xyxy": [0 if v is not None else None for v in nominal],
                     "all_four_boundaries_supported_as_approximate_visible_extrema": complete,
                     "nominal_iou_with_proxy": 1 if complete else None,
                     "nominal_width_over_proxy_width": 1 if complete else None,
                     "nominal_height_over_proxy_height": 1 if complete else None, "threshold_used": None}
                record["views"].append({"view": view, "inspection_completed": True,
                    "transformed_identity_support": "supported", "source_ownership_issue": "none_definite_found",
                    "proxy_contains_supported_visible_extent": "supported_at_review_resolution",
                    "endpoint_correspondence": "same_front_known_slots_preserved_unknown_slots_unchanged" if known else "both_unknown_slots_unchanged_no_corner_inference",
                    "proxy_approximation": "source_box_approximation" if view == "canvas_zero" else "source_box_plus_rotation_enclosure",
                    "training_view_status": "eligible_approximate_proxy", "proxy_bbox_xyxy": xyxy[:],
                    "quantitative_review": q, "notes": "PRIVATE_NOTE_DO_NOT_EXPORT"})
            review["records"].append(record)
        metadata.append(meta)
        reviews.append(review)
    totals = {"photographs": 2, "occupied_photographs": 1, "empty_photographs": 1,
              "fronts": 3, "known_endpoints": 3, "corner_counts": {"0": 1, "1": 1, "2": 1}}
    layout = {"protocol_sha256": digest, "photographs": metadata, "source_panel": {"totals": totals}}
    receipt = {"protocol_sha256": digest, "source_panel": {"totals": totals, "panel_identity_sha256": digest},
               "renderer_sha256": digest, "source_authentication": {key: digest for key in (
                   "capsule_sha256", "panel_manifest_sha256", "r146_geometry_helper_sha256", "roles_sha256", "source_parser_sha256")},
               "runtime": {"Pillow": "1.0", "numpy": "1.0", "opencv": "1.0"},
               "counts": {"source_images_decoded": 2, "source_labels_parsed": 2,
                          "source_targets": 3, "target_view_cells": 12, "raster_views": 8,
                          "other_role_labels_parsed": 0, "detector_forwards": 0, "training_updates": 0,
                          "single_target_detail_sheets": 3, "four_target_contact_sheets": 1, "overview_pages": 4},
               "per_photo_render_counts": [{"panel_label": name, "fronts": n, "details": n,
                                            "target_view_cells": 4 * n, "sheets": (n + 3) // 4}
                                           for name, n in [("P01", 3), ("P02", 0)]]}
    ledgers = [{"schema": "r149-private-visual-review-v1", "protocol_sha256": digest, "photos": reviews}]
    r148 = {"status": "complete", "source_census": {"photographs": 113, "fronts": 3131,
            "known_endpoints": 5676, "other_role_label_members_parsed": 0}, "conditions": []}
    for angle in [-20, -10, -5, 0, 5, 10, 20]:
        r148["conditions"].append({"canvas_width_height": [1472, 1472], "clockwise_degrees": angle,
            "scale": 1, "x_center_fraction": .5, "y_center_fraction": .5,
            "target_counts": {"source": 3131, "retained": 3131, "dropped": 0, "invalid_retained_boxes": 0},
            "endpoint_counts": {"source_known": 5676, "retained_known": 5676, "lost_to_canvas": 0,
                                "canvas_surviving_lost_to_target_filter": 0, "unknown_to_known": 0},
            "native_staged_parity": {"exact_retained_row_identities": True, "exact_visibility": True,
                                    "box_max_abs_error_px": 0, "point_max_abs_error_px": 0},
            "raw_both_known_X_order_violations": 0})
    return protocol, layout, receipt, ledgers, r148, digest


class AggregatePrivacyAndCoverageTest(unittest.TestCase):
    def test_exact_coverage_nullable_arithmetic_and_public_allowlist(self):
        args = fixture()
        result, receipt = audit.aggregate(*deepcopy(args), qualify_exploratory_all_f=True)
        self.assertEqual(result["coverage"]["original_target_cells"], 3)
        self.assertEqual(result["coverage"]["transformed_target_view_cells"], 9)
        self.assertEqual(result["coverage"]["known_source_endpoints"], 3)
        self.assertEqual(result["coverage"]["empty_canvas_views_reviewed"], 3)
        summary = result["quantitative"]["all_views"]
        self.assertEqual((summary["target_view_records"], summary["complete_boundary_boxes"],
                          summary["supported_boundary_fields"], summary["unsupported_boundary_fields"]),
                         (9, 3, 21, 15))
        self.assertEqual(summary["complete_box_metrics"]["nominal_iou_with_proxy"]["n"], 3)
        self.assertTrue(result["qualification"]["qualified_for_exploratory_all_F"])
        self.assertFalse(result["qualification"]["all_F_visual_certification"])
        for public in (result, receipt):
            audit.check_public_privacy(public, args[1], args[3])
            serialized = audit.json_bytes(public).decode()
            for secret in ["secret_camera_287", "private-capture", "PRIVATE_NOTE_DO_NOT_EXPORT",
                           "/secret/camera", "100.125", "nominal_visible_front_xyxy"]:
                self.assertNotIn(secret, serialized)
        self.assertIn("anchored", audit.json_bytes(result).decode())

        for mutation, error in [("missing", "row/view coverage"), ("duplicate", "duplicate view"),
                                ("imputed_null", "Unsupported boundary")]:
            changed = deepcopy(args)
            views = changed[3][0]["photos"][0]["records"][0]["views"]
            if mutation == "missing":
                views.pop()
            elif mutation == "duplicate":
                views.append(deepcopy(views[0]))
            else:
                changed[3][0]["photos"][0]["records"][1]["views"][0]["quantitative_review"]["nominal_minus_proxy_xyxy"][1] = 0
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, error):
                audit.aggregate(*changed)


if __name__ == "__main__":
    unittest.main()
