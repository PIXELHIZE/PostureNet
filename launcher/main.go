package main

import (
	"embed"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os/exec"
	"path"
	"runtime"
	"strconv"
	"time"
)

//go:embed dist
var assets embed.FS

func main() {
	port := flag.Int("port", 5198, "local HTTP port (0 picks an available port)")
	noOpen := flag.Bool("no-open", false, "start without opening a browser")
	flag.Parse()

	web, err := fs.Sub(assets, "dist")
	if err != nil {
		log.Fatal(err)
	}

	listener, err := net.Listen("tcp4", net.JoinHostPort("127.0.0.1", strconv.Itoa(*port)))
	if err != nil && *port == 5198 {
		listener, err = net.Listen("tcp4", "127.0.0.1:0")
	}
	if err != nil {
		log.Fatal(err)
	}

	host := listener.Addr().String()
	url := "http://" + host + "/"
	fmt.Println("PostureNet:", url)
	fmt.Println("Keep this window open. Close it to stop PostureNet.")

	if !*noOpen {
		go func() {
			if err := openBrowser(url); err != nil {
				log.Printf("Open %s in your browser: %v", url, err)
			}
		}()
	}

	files := http.FileServer(http.FS(web))
	server := http.Server{
		ReadHeaderTimeout: 5 * time.Second,
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Host != host {
				http.Error(w, "Use the PostureNet address shown in its window.", http.StatusBadRequest)
				return
			}

			switch path.Ext(r.URL.Path) {
			case ".js", ".mjs":
				w.Header().Set("Content-Type", "text/javascript; charset=utf-8")
			case ".wasm":
				w.Header().Set("Content-Type", "application/wasm")
			case ".onnx", ".task":
				w.Header().Set("Content-Type", "application/octet-stream")
			case ".json":
				w.Header().Set("Content-Type", "application/json")
			}
			files.ServeHTTP(w, r)
		}),
	}
	log.Fatal(server.Serve(listener))
}

func openBrowser(url string) error {
	switch runtime.GOOS {
	case "darwin":
		return exec.Command("/usr/bin/open", url).Run()
	case "windows":
		return exec.Command("rundll32.exe", "url.dll,FileProtocolHandler", url).Run()
	default:
		return exec.Command("xdg-open", url).Run()
	}
}
