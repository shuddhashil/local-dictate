$ErrorActionPreference = "Stop"
$ProjectDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$Launcher = Join-Path $ProjectDirectory "Launch_Local_Dictate.bat"
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "Local Dictate.lnk"

$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $Launcher
$Shortcut.WorkingDirectory = $ProjectDirectory
$Shortcut.Description = "Private local GPU speech-to-text dictation"
$Shortcut.Save()

Write-Host "Desktop shortcut created: $ShortcutPath"
