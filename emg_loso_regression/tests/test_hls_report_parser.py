"""Testes unitários do parser de relatórios XML do Vitis HLS (`scripts/parse_hls_reports.py`)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from parse_hls_reports import (  # type: ignore[import-not-found]
    discover_and_parse,
    export_hls_comparison,
    parse_csynth_xml,
)

_SAMPLE_7020_XML = """<profile>
  <UserAssignments>
    <Part>xc7z020clg400-1</Part>
    <TargetClockPeriod>10.00</TargetClockPeriod>
  </UserAssignments>
  <PerformanceEstimates>
    <SummaryOfTimingAnalysis>
      <EstimatedClockPeriod>8.000</EstimatedClockPeriod>
    </SummaryOfTimingAnalysis>
    <SummaryOfOverallLatency>
      <Average-caseLatency>1250</Average-caseLatency>
      <Worst-caseLatency>1250</Worst-caseLatency>
      <Interval-max>1000</Interval-max>
    </SummaryOfOverallLatency>
  </PerformanceEstimates>
  <AreaEstimates>
    <Resources>
      <BRAM_18K>40</BRAM_18K>
      <DSP>24</DSP>
      <FF>3200</FF>
      <LUT>4800</LUT>
    </Resources>
    <AvailableResources>
      <BRAM_18K>280</BRAM_18K>
      <DSP>220</DSP>
      <FF>106400</FF>
      <LUT>53200</LUT>
    </AvailableResources>
  </AreaEstimates>
</profile>
"""

_SAMPLE_7010_OVERFLOW_XML = """<profile>
  <UserAssignments>
    <Part>xc7z010clg400-1</Part>
    <TargetClockPeriod>10.00</TargetClockPeriod>
  </UserAssignments>
  <PerformanceEstimates>
    <SummaryOfTimingAnalysis>
      <EstimatedClockPeriod>10.000</EstimatedClockPeriod>
    </SummaryOfTimingAnalysis>
    <SummaryOfOverallLatency>
      <Average-caseLatency>2000</Average-caseLatency>
    </SummaryOfOverallLatency>
  </PerformanceEstimates>
  <AreaEstimates>
    <Resources>
      <BRAM_18K>140</BRAM_18K>
      <DSP48E>20</DSP48E>
      <FF>3000</FF>
      <LUT>5000</LUT>
    </Resources>
    <AvailableResources>
      <BRAM_18K>120</BRAM_18K>
      <DSP48E>80</DSP48E>
      <FF>35200</FF>
      <LUT>17600</LUT>
    </AvailableResources>
  </AreaEstimates>
</profile>
"""


class TestHlsReportParser(unittest.TestCase):
    def test_parse_7020_valid_xml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "biomlp_csynth.xml"
            xml_path.write_text(_SAMPLE_7020_XML, encoding="utf-8")

            row = parse_csynth_xml(xml_path, model="biomlp_temporal", board="zynq7020")
            self.assertEqual(row["part"], "xc7z020clg400-1")
            self.assertAlmostEqual(float(row["fmax_mhz"]), 125.0, places=2)  # type: ignore[arg-type]
            self.assertAlmostEqual(float(row["latency_us"]), 10.0, places=3)  # type: ignore[arg-type]
            self.assertAlmostEqual(float(row["throughput_inf_s"]), 125000.0, places=1)  # type: ignore[arg-type]
            self.assertEqual(row["dsp"], 24)
            self.assertEqual(row["fits_device"], "YES")

    def test_parse_7010_overflow_and_legacy_dsp48e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "biomlp_csynth.xml"
            xml_path.write_text(_SAMPLE_7010_OVERFLOW_XML, encoding="utf-8")

            row = parse_csynth_xml(xml_path, model="biomlp_temporal", board="zynq7010")
            self.assertEqual(row["dsp"], 20)
            self.assertEqual(row["interval_cycles"], 2000)
            self.assertGreater(float(row["bram_pct"]), 100.0)  # type: ignore[arg-type]
            self.assertEqual(row["fits_device"], "OVERFLOW (BRAM)")

    def test_discover_and_export_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "hls_build"
            r1 = build_dir / "prj_biomlp_temporal" / "sol_zynq7020" / "syn" / "report"
            r2 = build_dir / "prj_biomlp_temporal" / "sol_zynq7010" / "syn" / "report"
            r1.mkdir(parents=True)
            r2.mkdir(parents=True)
            (r1 / "biomlp_temporal_infer_csynth.xml").write_text(_SAMPLE_7020_XML, encoding="utf-8")
            (r2 / "biomlp_temporal_infer_csynth.xml").write_text(_SAMPLE_7010_OVERFLOW_XML, encoding="utf-8")

            rows = discover_and_parse(build_dir)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["board"], "zynq7010")
            self.assertEqual(rows[1]["board"], "zynq7020")

            csv_p, md_p = export_hls_comparison(rows, Path(tmp) / "out")
            self.assertTrue(csv_p.exists())
            self.assertTrue(md_p.exists())
            md_text = md_p.read_text(encoding="utf-8")
            self.assertIn("OVERFLOW (BRAM)", md_text)
            self.assertIn("xc7z020clg400-1", md_text)


if __name__ == "__main__":
    unittest.main()
