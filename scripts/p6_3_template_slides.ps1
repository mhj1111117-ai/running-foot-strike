# 데모 영상 배경으로 쓸 슬라이드 이미지 만들기: 수업 보고서 템플릿(Final_Project_Report_Template.pptx)의 제목만 바꿔서 PNG로 내보냄
# PowerPoint가 설치돼 있어야 함. 템플릿 원본은 저장하지 않고 닫음
# 실행 (PowerShell): .\scripts\p6_3_template_slides.ps1 -Template "<템플릿 경로>"
# 결과: data/output/demo/slides/*.png (1920x1080) -> p6_2_demo_reel.py가 사용

param([string]$Template = "$HOME\Downloads\Final_Project_Report_Template.pptx")

$root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $root "data\output\demo\slides"
New-Item -ItemType Directory -Force $out | Out-Null
Remove-Item "$out\*.png" -ErrorAction SilentlyContinue   # 예전 슬라이드 이미지 지우고 새로 만듦

# (파일 이름, 제목) - 머리글은 모두 "Final Project · Demo"
# 가이드: 데모에는 모델 설명을 넣지 않음 (클래스 이름 자막만 가능) -> 테스트 조건·결과 슬라이드는 뺌
$pages = @(
    @("01_classes", "01  세 가지 착지 방식  Classes"),
    @("02_scene1", "02  리어풋"),
    @("03_scene2", "03  포어풋"),
    @("04_scene3", "04  미드풋"),
    @("05_scene4", "05  포어풋  9km/h"),
    @("06_scene5", "06  포어풋  뒤에서 찍은 영상")
)

$pp = New-Object -ComObject PowerPoint.Application
$p = $pp.Presentations.Open($Template, $true, $false, $false)   # 읽기 전용으로 열기

# 1번 표지: 제목만 바꿈
$p.Slides(1).Shapes("TextBox 11").TextFrame.TextRange.Text = "러닝 착지 방식 분류  Demo"
$p.Slides(1).Export("$out\00_title.png", "PNG", 1920, 1080)

# 3번(빈 본문 슬라이드)을 복사해서 제목만 바꿔 내보냄. 슬라이드 번호도 순서대로 붙음
$base = $p.Slides(3)
$k = 2
foreach ($pg in $pages) {
    $s = $base.Duplicate().Item(1)
    $s.MoveTo($k)   # 데모 순서대로 쪽 번호가 2, 3, 4... 가 되게
    $k++
    $s.Shapes("TextBox 5").TextFrame.TextRange.Text = "Final Project · Demo"
    $s.Shapes("TextBox 6").TextFrame.TextRange.Text = $pg[1]
    $s.Export("$out\$($pg[0]).png", "PNG", 1920, 1080)
}   # 복사한 슬라이드는 지우지 않음 (저장 안 하고 닫으니까 원본은 그대로)

# 마지막 감사 슬라이드
$p.Slides($p.Slides.Count).Export("$out\09_end.png", "PNG", 1920, 1080)

$p.Close()
$pp.Quit()
Get-ChildItem $out | Select-Object Name
