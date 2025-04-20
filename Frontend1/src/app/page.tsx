'use client'

import React from 'react';
import Link from 'next/link';

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 to-slate-100">
      {/* Hero Section */}
      <div className="relative overflow-hidden">
        <div className="max-w-6xl mx-auto px-4 sm:px-6">
          <div className="pt-16 pb-20 md:pt-24 md:pb-28">
            <div className="text-center md:text-left md:flex md:items-center md:justify-between">
              <div className="md:max-w-xl mb-8 md:mb-0 md:mr-12">
                <h1 className="text-4xl md:text-5xl font-bold text-slate-800 mb-6 leading-tight">
                  Intelligent Container Defect Detection & Repair Analysis
                </h1>
                <p className="text-xl text-slate-600 mb-8">
                  Our AI-powered system identifies rust, dents, and holes in shipping containers,
                  providing accurate cost estimates and repair time predictions.
                </p>
                <div className="flex flex-col sm:flex-row gap-4 justify-center md:justify-start">
                  <Link
                    href="/detect"
                    className="bg-blue-500 hover:bg-blue-600 text-white font-medium px-8 py-3 rounded-lg transition-colors duration-200 text-center"
                  >
                    Analyze Container Now
                  </Link>
                  <a
                    href="#features"
                    className="border border-slate-300 hover:border-slate-400 bg-white text-slate-700 font-medium px-8 py-3 rounded-lg transition-colors duration-200 text-center"
                  >
                    Learn More
                  </a>
                </div>
              </div>
              <div className="md:flex-shrink-0 relative">
                <div className="relative max-w-lg mx-auto md:mr-0">
                  <div className="absolute inset-0 bg-gradient-to-tr from-blue-500/20 to-indigo-500/20 rounded-2xl transform rotate-2"></div>
                  <div className="bg-white p-3 shadow-xl rounded-xl relative transform -rotate-1">
                    <img
                      src="https://images.unsplash.com/photo-1557075421-ab09bb914fa6?q=80&w=2574&auto=format&fit=crop&ixlib=rb-4.0.3&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D"
                      alt="Container with highlighted defects"
                      className="rounded-lg w-full h-100 shadow-lg"
                    />

                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Features Section */}
      <div id="features" className="py-16 bg-white">
        <div className="max-w-6xl mx-auto px-4 sm:px-6">
          <div className="text-center mb-12">
            <h2 className="text-3xl font-bold text-slate-800 mb-4">How It Works</h2>
            <p className="text-lg text-slate-600 max-w-2xl mx-auto">
              Our advanced AI technology streamlines the container inspection process, saving you time and money.
            </p>
          </div>

          <div className="grid md:grid-cols-3 gap-8">
            {/* Feature 1 */}
            <div className="bg-slate-50 rounded-xl p-6 shadow-sm hover:shadow-md transition-shadow">
              <div className="bg-blue-100 rounded-full w-12 h-12 flex items-center justify-center mb-4">
                <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6 text-blue-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M3 9a2 2 0 012-2h.93a2 2 0 001.664-.89l.812-1.22A2 2 0 0110.07 4h3.86a2 2 0 011.664.89l.812 1.22A2 2 0 0018.07 7H19a2 2 0 012 2v9a2 2 0 01-2 2H5a2 2 0 01-2-2V9z" />
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 13a3 3 0 11-6 0 3 3 0 016 0z" />
                </svg>
              </div>
              <h3 className="text-xl font-semibold text-slate-800 mb-2">Upload Image</h3>
              <p className="text-slate-600">
                Simply upload an image of your shipping container from any device. Our system accepts images from smartphones, drones, or professional cameras.
              </p>
            </div>

            {/* Feature 2 */}
            <div className="bg-slate-50 rounded-xl p-6 shadow-sm hover:shadow-md transition-shadow">
              <div className="bg-indigo-100 rounded-full w-12 h-12 flex items-center justify-center mb-4">
                <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6 text-indigo-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2" />
                </svg>
              </div>
              <h3 className="text-xl font-semibold text-slate-800 mb-2">AI Analysis</h3>
              <p className="text-slate-600">
                Our advanced AI algorithms detect and classify defects, including rust spots, dents, and holes with high accuracy and confidence scores.
              </p>
            </div>

            {/* Feature 3 */}
            <div className="bg-slate-50 rounded-xl p-6 shadow-sm hover:shadow-md transition-shadow">
              <div className="bg-green-100 rounded-full w-12 h-12 flex items-center justify-center mb-4">
                <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6 text-green-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
              </div>
              <h3 className="text-xl font-semibold text-slate-800 mb-2">Receive Estimates</h3>
              <p className="text-slate-600">
                Get instant repair cost estimates and time predictions based on the type and severity of detected defects, helping you plan maintenance effectively.
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Benefits Section */}
      <div className="py-16 bg-slate-50">
        <div className="max-w-6xl mx-auto px-4 sm:px-6">
          <div className="flex flex-col md:flex-row gap-12 items-center">
            <div className="md:w-1/2">
              <div className="bg-white p-2 rounded-xl shadow-lg">
                <div className="grid grid-cols-2 gap-2">
                  <div className="bg-amber-100 rounded-lg p-4 text-center">
                    <div className="inline-block w-4 h-4 rounded-full bg-amber-500 mb-2"></div>
                    <p className="text-amber-800 font-medium">Rust Detection</p>
                  </div>
                  <div className="bg-blue-100 rounded-lg p-4 text-center">
                    <div className="inline-block w-4 h-4 rounded-full bg-blue-500 mb-2"></div>
                    <p className="text-blue-800 font-medium">Dent Analysis</p>
                  </div>
                  <div className="bg-red-100 rounded-lg p-4 text-center">
                    <div className="inline-block w-4 h-4 rounded-full bg-red-500 mb-2"></div>
                    <p className="text-red-800 font-medium">Hole Detection</p>
                  </div>
                  <div className="bg-green-100 rounded-lg p-4 text-center">
                    <div className="inline-block w-4 h-4 rounded-full bg-green-500 mb-2"></div>
                    <p className="text-green-800 font-medium">Cost Estimation</p>
                  </div>
                </div>
              </div>
            </div>
            <div className="md:w-1/2">
              <h2 className="text-3xl font-bold text-slate-800 mb-4">Why Choose Our Service?</h2>
              <div className="space-y-4">
                <div className="flex">
                  <div className="flex-shrink-0 mt-1">
                    <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5 text-blue-500" viewBox="0 0 20 20" fill="currentColor">
                      <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd" />
                    </svg>
                  </div>
                  <div className="ml-3">
                    <p className="text-slate-700"><span className="font-medium">Time Efficiency:</span> Reduce inspection time from hours to minutes with our automated detection system.</p>
                  </div>
                </div>
                <div className="flex">
                  <div className="flex-shrink-0 mt-1">
                    <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5 text-blue-500" viewBox="0 0 20 20" fill="currentColor">
                      <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd" />
                    </svg>
                  </div>
                  <div className="ml-3">
                    <p className="text-slate-700"><span className="font-medium">Cost Planning:</span> Accurate repair estimates help you budget and plan maintenance schedules with confidence.</p>
                  </div>
                </div>
                <div className="flex">
                  <div className="flex-shrink-0 mt-1">
                    <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5 text-blue-500" viewBox="0 0 20 20" fill="currentColor">
                      <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd" />
                    </svg>
                  </div>
                  <div className="ml-3">
                    <p className="text-slate-700"><span className="font-medium">High Accuracy:</span> Our AI model is trained on thousands of container images for reliable defect detection.</p>
                  </div>
                </div>
                <div className="flex">
                  <div className="flex-shrink-0 mt-1">
                    <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5 text-blue-500" viewBox="0 0 20 20" fill="currentColor">
                      <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd" />
                    </svg>
                  </div>
                  <div className="ml-3">
                    <p className="text-slate-700"><span className="font-medium">Ease of Use:</span> No technical expertise required—simply upload an image and get results in seconds.</p>
                  </div>
                </div>
              </div>
              <div className="mt-8">
                <Link
                  href="/detect"
                  className="bg-blue-500 hover:bg-blue-600 text-white font-medium px-6 py-3 rounded-lg transition-colors duration-200"
                >
                  Try It Now
                </Link>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Testimonials/Stats Section */}
      {/* <div className="py-16 bg-white">
        <div className="max-w-6xl mx-auto px-4 sm:px-6">
          <div className="text-center mb-12">
            <h2 className="text-3xl font-bold text-slate-800 mb-4">Trusted by Industry Leaders</h2>
            <p className="text-lg text-slate-600 max-w-2xl mx-auto">
              See the impact our container defect detection technology has made for shipping companies worldwide.
            </p>
          </div>

          <div className="grid md:grid-cols-3 gap-8">
            <div className="bg-slate-50 p-6 rounded-xl shadow-sm">
              <div className="text-4xl font-bold text-blue-500 mb-2">98%</div>
              <h3 className="text-xl font-medium text-slate-800 mb-2">Detection Accuracy</h3>
              <p className="text-slate-600">
                Our AI consistently identifies defects with exceptional precision across various lighting conditions.
              </p>
            </div>
            <div className="bg-slate-50 p-6 rounded-xl shadow-sm">
              <div className="text-4xl font-bold text-blue-500 mb-2">75%</div>
              <h3 className="text-xl font-medium text-slate-800 mb-2">Inspection Time Saved</h3>
              <p className="text-slate-600">
                Clients report significant time savings compared to traditional manual inspection methods.
              </p>
            </div>
            <div className="bg-slate-50 p-6 rounded-xl shadow-sm">
              <div className="text-4xl font-bold text-blue-500 mb-2">30%</div>
              <h3 className="text-xl font-medium text-slate-800 mb-2">Maintenance Cost Reduction</h3>
              <p className="text-slate-600">
                Early detection helps prevent escalation of defects, resulting in lower overall repair costs.
              </p>
            </div>
          </div>
        </div>
      </div> */}

      {/* CTA Section */}
      <div className="py-16 bg-gradient-to-r from-blue-500 to-indigo-600 text-white">
        <div className="max-w-4xl mx-auto px-4 sm:px-6 text-center">
          <h2 className="text-3xl font-bold mb-4">Ready to Streamline Your Container Inspections?</h2>
          <p className="text-xl opacity-90 mb-8 max-w-2xl mx-auto">
            Start using our AI-powered defect detection system today and experience faster, more accurate container maintenance planning.
          </p>
          <div className="flex flex-col sm:flex-row gap-4 justify-center">
            <Link
              href="/detect"
              className="bg-white text-blue-600 hover:bg-blue-50 font-medium px-8 py-3 rounded-lg transition-colors duration-200"
            >
              Analyze Container Now
            </Link>
            <a
              href="#contact"
              className="border border-white hover:bg-white/10 text-white font-medium px-8 py-3 rounded-lg transition-colors duration-200"
            >
              Contact Sales
            </a>
          </div>
        </div>
      </div>

      {/* Footer */}
      <footer className="bg-slate-800 text-slate-300 py-12">
        <div className="max-w-6xl mx-auto px-4 sm:px-6">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-8">
            <div>
              <h3 className="text-white font-medium text-lg mb-4">Container Defect Analysis</h3>
              <p className="text-slate-400 mb-4">
                Advanced AI-powered detection and estimation for shipping container maintenance.
              </p>
              <div className="flex space-x-4">
                <a href="#" className="text-slate-400 hover:text-white">
                  <span className="sr-only">Twitter</span>
                  <svg className="h-6 w-6" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true">
                    <path d="M8.29 20.251c7.547 0 11.675-6.253 11.675-11.675 0-.178 0-.355-.012-.53A8.348 8.348 0 0022 5.92a8.19 8.19 0 01-2.357.646 4.118 4.118 0 001.804-2.27 8.224 8.224 0 01-2.605.996 4.107 4.107 0 00-6.993 3.743 11.65 11.65 0 01-8.457-4.287 4.106 4.106 0 001.27 5.477A4.072 4.072 0 012.8 9.713v.052a4.105 4.105 0 003.292 4.022 4.095 4.095 0 01-1.853.07 4.108 4.108 0 003.834 2.85A8.233 8.233 0 012 18.407a11.616 11.616 0 006.29 1.84" />
                  </svg>
                </a>
                <a href="#" className="text-slate-400 hover:text-white">
                  <span className="sr-only">LinkedIn</span>
                  <svg className="h-6 w-6" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true">
                    <path d="M19 0h-14c-2.761 0-5 2.239-5 5v14c0 2.761 2.239 5 5 5h14c2.762 0 5-2.239 5-5v-14c0-2.761-2.238-5-5-5zm-11 19h-3v-11h3v11zm-1.5-12.268c-.966 0-1.75-.79-1.75-1.764s.784-1.764 1.75-1.764 1.75.79 1.75 1.764-.783 1.764-1.75 1.764zm13.5 12.268h-3v-5.604c0-3.368-4-3.113-4 0v5.604h-3v-11h3v1.765c1.396-2.586 7-2.777 7 2.476v6.759z" />
                  </svg>
                </a>
              </div>
            </div>
            <div>
              <h3 className="text-white font-medium text-lg mb-4">Solutions</h3>
              <ul className="space-y-2">
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">Container Inspection</a></li>
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">Fleet Management</a></li>
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">Cost Estimation</a></li>
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">Maintenance Planning</a></li>
              </ul>
            </div>
            <div>
              <h3 className="text-white font-medium text-lg mb-4">Company</h3>
              <ul className="space-y-2">
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">About Us</a></li>
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">Careers</a></li>
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">Blog</a></li>
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">Contact</a></li>
              </ul>
            </div>
            <div>
              <h3 className="text-white font-medium text-lg mb-4">Resources</h3>
              <ul className="space-y-2">
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">Documentation</a></li>
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">API Reference</a></li>
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">Support</a></li>
                <li><a href="#" className="text-slate-400 hover:text-white transition-colors">Privacy Policy</a></li>
              </ul>
            </div>
          </div>
          <div className="mt-8 pt-8 border-t border-slate-700 text-center">
            <p>&copy; {new Date().getFullYear()} Container Defect Analysis System. All rights reserved.</p>
          </div>
        </div>
      </footer>
    </div>
  );
}