"""Stage E - validation and method selection.

Evaluation levels (approach report, Stage E table):
  reference quality   PSNR, SSIM, LPIPS, CIEDE2000 colour error   (paired datasets)
  perceptual          UCIQE, UIQM (supporting only)
  structure           texture preservation and edge recall versus the INPUT
  temporal            RAFT motion-aligned error                   (video; temporal.py)
  inspection task     detector metrics                            (detection/, later)
"""
