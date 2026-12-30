Option Explicit
Dim shell, fso, base, venvPy
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
base = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = base
venvPy = base & "\.venv\Scripts\pythonw.exe"
If fso.FileExists(venvPy) Then
    shell.Run """" & venvPy & """ launcher.py", 0, False
Else
    shell.Run "pythonw launcher.py", 0, False
End If
