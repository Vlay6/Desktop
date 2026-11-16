from google_auth_oauthlib.flow import InstalledAppFlow

# Opens your browser to log into Google and saves a fresh token
SCOPES = ['https://www.googleapis.com/auth/drive.file']
flow = InstalledAppFlow.from_client_secrets_file('/root/app/client_secret.json', SCOPES)
creds = flow.run_local_server(port=0)

with open('/root/app/token.json', 'w') as token:
    token.write(creds.to_json())
    
print("\nSUCCESS! Fresh token.json created. You can now deploy to Modal.")