{{- define "quantnews.name" -}}{{ .Release.Name }}-forecast-api{{- end -}}
{{- define "quantnews.labels" -}}
app.kubernetes.io/name: forecast-api
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end -}}
