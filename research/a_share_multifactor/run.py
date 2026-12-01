"""离线复现研究；--from-sources 从来源文件和公告开始构建。"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-sources",action="store_true")
    args=parser.parse_args()
    steps=[]
    if args.from_sources:
        steps.extend([["download.py"],["market.py"],["fundamentals.py","prepare"],["sse_disclosures.py"],["sina_disclosures.py"],["issuer_income.py","192"],["issuer_income.py","early"],["issuer_income.py","q3"],["issuer_income.py","alternate"],["issuer_income.py","freeze"],
                      ["fundamentals.py","build"]])
    steps.extend([["check_vintages.py"],["verify_data.py"],["check_execution.py"],["study.py"],["summarize.py"],["check_outputs.py"],["five_factor_final.py"],["report.py"],["study.py","--original-validation"]])
    for script,*arguments in steps:
        print(" ".join([script,*arguments]),flush=True)
        subprocess.run([sys.executable,str(ROOT/script),*arguments],cwd=ROOT,check=True)

if __name__=="__main__":
    main()

